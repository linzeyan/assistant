import Foundation
import Observation
import Testing

@testable import assistant_mac

@MainActor
struct BackendProgressTests {
    private func snapshot(
        bytes: Int = 0, loading: String? = nil, loaded: [String] = []
    ) throws -> ProgressDTO {
        let body: [String: Any] = [
            "downloads": [["repo_id": "org/m", "status": "downloading", "downloaded_bytes": bytes]],
            "installs": [["feature": "audio", "package": "mlx-whisper", "status": "installing",
                          "error": NSNull()]],
            "loading": loading ?? NSNull(), "loaded": loaded, "versions_revision": 3,
        ]
        let line = "data: " + String(decoding: try JSONSerialization.data(withJSONObject: body), as: UTF8.self)
        return try #require(AssistantClient.parseProgressLine(line))
    }

    @Test func aStreamLineCarriesTheWholeState() throws {
        let progress = BackendProgress()
        progress.apply(try snapshot(bytes: 7, loading: "org/big", loaded: ["org/small"]))
        #expect(progress.downloads.first?.downloadedBytes == 7)
        #expect(progress.installs.first?.status == "installing")
        #expect(progress.loading == "org/big")
        #expect(progress.loaded == ["org/small"])
        #expect(progress.versionsRevision == 3)
    }

    @Test func keepalivesAreNotEvents() {
        #expect(AssistantClient.parseProgressLine(": keepalive") == nil)
        #expect(AssistantClient.parseProgressLine("") == nil)
    }

    /// The figures move every second of a download that can take hours. The chat and the model
    /// list read only `loading` and `loaded`, and must not be redrawn each time.
    @Test func downloadFiguresDoNotRedrawTheViewsThatReadTheLoadedModels() throws {
        let progress = BackendProgress()
        progress.apply(try snapshot(bytes: 1, loaded: ["org/small"]))
        let redraws = Counter()
        withObservationTracking {
            _ = (progress.loading, progress.loaded, progress.installs)
        } onChange: { redraws.count += 1 }
        progress.apply(try snapshot(bytes: 2, loaded: ["org/small"]))
        #expect(redraws.count == 0)
        progress.apply(try snapshot(bytes: 2, loading: "org/big", loaded: ["org/small"]))
        #expect(redraws.count == 1)
    }

    /// The bubble must name the load this turn waits for, not one that Telegram started while
    /// this chat's model is already answering.
    @Test func aTurnWaitsForALoadOnlyWhenItsOwnModelIsNotInMemory() throws {
        let progress = BackendProgress()
        progress.apply(try snapshot(loading: "org/big", loaded: ["org/small"]))
        #expect(progress.loadBlocking("org/big") == "org/big")
        #expect(progress.loadBlocking("org/other") == "org/big")
        #expect(progress.loadBlocking("org/small") == nil)
        #expect(progress.loadBlocking(nil) == nil)
        progress.apply(try snapshot(loaded: ["org/small"]))
        #expect(progress.loadBlocking("org/big") == nil)
    }

    private final class Counter: @unchecked Sendable { var count = 0 }
}
