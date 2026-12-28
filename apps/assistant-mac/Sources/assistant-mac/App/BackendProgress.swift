import Foundation
import Observation

/// What the backend is doing in the background, as it reports it (`GET /progress`): downloads,
/// tool installs and model loads, whoever started them. `@Observable`, so the once-a-second
/// download figures redraw the Downloads list and nothing else.
@MainActor
@Observable
final class BackendProgress {
    private(set) var downloads: [DownloadDTO] = []
    private(set) var installs: [InstallDTO] = []
    /// The model being read into memory right now.
    private(set) var loading: String?
    private(set) var loaded: [String] = []
    private(set) var versionsRevision = 0

    /// Follow the stream until the task is cancelled, opening it again whenever it ends: a
    /// backend restart ends it.
    func follow(_ client: AssistantClient) async {
        while !Task.isCancelled {
            do {
                for try await snapshot in client.progress() { apply(snapshot) }
            } catch {
                // RootView's banner already says when the backend can't be reached.
            }
            loading = nil
            try? await Task.sleep(for: .seconds(1))
        }
    }

    func apply(_ snapshot: ProgressDTO) {
        if downloads != snapshot.downloads { downloads = snapshot.downloads }
        if installs != snapshot.installs { installs = snapshot.installs }
        if loading != snapshot.loading { loading = snapshot.loading }
        if loaded != snapshot.loaded { loaded = snapshot.loaded }
        if versionsRevision != snapshot.versionsRevision { versionsRevision = snapshot.versionsRevision }
    }

    /// The load a turn of `model` is waiting for. Loads run one at a time, so a model that isn't
    /// in memory waits for whichever is running; one that is in memory waits for none.
    func loadBlocking(_ model: String?) -> String? {
        guard let loading, let model, !loaded.contains(model) else { return nil }
        return loading
    }
}
