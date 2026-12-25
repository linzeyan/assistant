import Foundation
import Testing

@testable import assistant_mac

struct BackendPortTests {
    /// After an app update the old backend is stopped by its port. The app keeps connections to
    /// that backend, and everything connected was stopped with it: the app quit itself.
    @Test func fb20261225c_onlyTheServerIsFoundOnThePort() async throws {
        let port = 40_000 + Int(getpid()) % 20_000
        let server = Process()
        server.executableURL = URL(fileURLWithPath: "/usr/bin/nc")
        server.arguments = ["-l", "127.0.0.1", String(port)]
        server.standardInput = Pipe()
        try server.run()
        defer { server.terminate() }

        let client = socket(AF_INET, SOCK_STREAM, 0)
        defer { close(client) }
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = UInt16(port).bigEndian
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        // nc stops listening once it has its one client, so look before connecting.
        var found: [pid_t] = []
        for _ in 0..<50 where found.isEmpty {
            found = BackendProcess.listeners(onPort: port)
            if found.isEmpty { try await Task.sleep(nanoseconds: 100_000_000) }
        }
        #expect(found == [server.processIdentifier])

        let connected = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(client, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        #expect(connected == 0)
        #expect(!BackendProcess.listeners(onPort: port).contains(getpid()))
    }
}
