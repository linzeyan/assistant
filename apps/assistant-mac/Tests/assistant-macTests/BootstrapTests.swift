import Foundation
import Testing

@testable import assistant_mac

struct BootstrapTests {
    /// bootstrap.sh leaves this hash in the venv. An app that computes another one reinstalls at
    /// every launch, and one that skips the locked versions never brings them to an old install.
    @Test func theAppAndBootstrapHashTheSameThing() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let wheel = folder.appendingPathComponent("a.whl")
        let lock = folder.appendingPathComponent("requirements.txt")
        try Data("wheel".utf8).write(to: wheel)
        try Data("starlette==1.10.0".utf8).write(to: lock)

        let shell = Process()
        shell.executableURL = URL(fileURLWithPath: "/bin/bash")
        shell.arguments = ["-c", "cat \"$1\" \"$2\" | shasum -a 256 | awk '{print $1}'", "-", wheel.path, lock.path]
        let pipe = Pipe()
        shell.standardOutput = pipe
        try shell.run()
        let written = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            .trimmingCharacters(in: .whitespacesAndNewlines)

        #expect(Bootstrap.sha256(of: [wheel, lock]) == written)
        #expect(Bootstrap.sha256(of: [wheel]) != written)
    }
}
