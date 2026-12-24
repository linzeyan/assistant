import Foundation
import Observation
import Testing

@testable import assistant_mac

/// A whole turn through the real client, with a stubbed `/chat`. Text is shown in batches
/// rather than token by token, so these pin what batching must not change (nothing lost,
/// nothing out of order) and what it is for (far fewer redraws than tokens).
@MainActor
@Suite(.serialized)
struct ChatStreamTests {
    private final class StubBackend: URLProtocol, @unchecked Sendable {
        nonisolated(unsafe) static var events: [String] = []
        nonisolated(unsafe) static var staysOpen = false

        override class func canInit(with request: URLRequest) -> Bool { request.url?.host == "stub.local" }
        override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
        override func stopLoading() {}
        override func startLoading() {
            let head = HTTPURLResponse(
                url: request.url!, statusCode: 200, httpVersion: nil,
                headerFields: ["Content-Type": "text/event-stream"])!
            client?.urlProtocol(self, didReceive: head, cacheStoragePolicy: .notAllowed)
            for event in Self.events { client?.urlProtocol(self, didLoad: Data("data: \(event)\n\n".utf8)) }
            if !Self.staysOpen { client?.urlProtocolDidFinishLoading(self) }
        }
    }

    /// Counts how often a view that shows `messages` would be redrawn.
    @MainActor private final class Redraws {
        var count = 0
        init(_ model: ChatModel) { watch(model) }

        private func watch(_ model: ChatModel) {
            withObservationTracking { _ = model.messages } onChange: {
                Task { @MainActor in
                    self.count += 1
                    self.watch(model)
                }
            }
        }
    }

    private func start(_ events: [String], staysOpen: Bool = false) -> ChatModel {
        URLProtocol.registerClass(StubBackend.self)
        StubBackend.events = events
        StubBackend.staysOpen = staysOpen
        let model = ChatModel()
        model.input = "go"
        model.send(model: "m", client: AssistantClient(baseURL: URL(string: "http://stub.local")!))
        return model
    }

    private func wait(until done: () -> Bool) async {
        for _ in 0..<1000 where !done() { try? await Task.sleep(for: .milliseconds(10)) }
    }

    private func deltas(_ range: Range<Int>) -> [String] {
        range.map { #"{"type":"assistant_delta","content":"\#($0) "}"# }
    }

    @Test func fb20261224e_aTurnKeepsEveryTokenWithoutARedrawForEach() async {
        let model = start(
            deltas(0..<3000) + [#"{"type":"tool_call","name":"read_file"}"#]
                + deltas(3000..<3010) + [#"{"type":"done"}"#])
        let redraws = Redraws(model)
        await wait { !model.streaming }
        #expect(model.messages.map(\.role) == ["user", "assistant", "tool", "assistant"])
        #expect(model.messages[1].text == (0..<3000).map { "\($0) " }.joined())
        #expect(model.messages.last?.text == (3000..<3010).map { "\($0) " }.joined())
        #expect(redraws.count < 300, "one redraw per token makes a long answer freeze the window")
    }

    @Test func textKeepsAppearingWhileTheTurnIsStillRunning() async {
        let model = start(deltas(0..<200), staysOpen: true)
        await wait { model.messages.last?.text.hasSuffix("199 ") == true }
        #expect(model.streaming)
        #expect(model.messages.last?.text == (0..<200).map { "\($0) " }.joined())
        model.stop()
        #expect(model.messages.map(\.role) == ["user", "assistant", "tool"])
    }
}
