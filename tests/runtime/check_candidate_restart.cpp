#include "prefill/candidate_restart_fixture.h"
#include <cstdio>
#include <sys/wait.h>

using namespace ds41_fixture;
namespace {
void validate_restart(const std::filesystem::path &directory, bool corrupt, bool wrong_source) {
    const auto original = RestartRecord::read(directory);
    assert(getpid() != original.producer);
    CandidateRestartFixture fixture;
    auto proposals = quant::discover_candidates(directory, fixture.source, [] { return true; });
    assert(proposals.size() == 1 && proposals[0].id == original.id);
    const auto loaded = quant::load_candidate(directory, original.id, proposals[0].provenance,
                                               [] { return true; });
    assert(!loaded.accepted); // authenticated old evidence is never approval
    if (corrupt) {
        std::fstream payload(directory / original.id / "0.bin",
                             std::ios::in | std::ios::out | std::ios::binary);
        char value = 0;
        payload.get(value);
        payload.seekp(0);
        payload.put(char(value ^ 1));
        payload.close();
    }
    if (wrong_source) fixture.source.source_identity = std::string(64, 'b');
    auto state = std::make_shared<maintenance::IdleState>();
    state->generation = uint64_t(getpid());
    const maintenance::IdleLease idle(state, state->generation.load());
    assert(idle.generation() != original.generation);
    auto [current, older] = fixture.cohorts(true);
    quant::RestartQuarantine quarantine;
    unsigned rejected = 0, recovered = 0;
    auto attempt = [&](const maintenance::SampleBatch &samples) {
        return quant::try_restart_proposals(proposals, fixture.source.source_identity, quarantine,
            [&](const quant::StoredCandidate &proposal) {
                return quant::revalidate_stored_candidate(directory, proposal, fixture.source,
                    fixture.official, fixture.baseline, samples, older, idle);
            }, [&] { ++recovered; },
            [&](const quant::StoredCandidate &, const std::exception &) { ++rejected; });
    };
    if (corrupt || wrong_source) {
        auto choice = attempt(current);
        assert(!choice.candidate && choice.id.empty() && !choice.waiting_for_samples);
        assert(rejected == 1 && recovered == 1);
        assert(quarantine.contains(fixture.source.source_identity, original.id));
        // The selector returns no replacement: serving keeps its incumbent.
        std::puts("PASS restart corrupt/source mismatch rejected; baseline retained");
        return;
    }
    auto incomplete = current;
    incomplete.samples.pop_back(); // only one independent current held-out request
    auto waiting = attempt(incomplete);
    assert(waiting.waiting_for_samples && !waiting.candidate && waiting.id.empty());
    assert(!rejected && !recovered && !quarantine.contains(fixture.source.source_identity, original.id));
    auto accepted = attempt(current);
    assert(accepted.candidate && accepted.candidate->accepted && accepted.id == original.id);
    assert(accepted.candidate->calibration_hash == original.calibration);
    assert(accepted.candidate->current_hash != original.current);
    assert(accepted.candidate->older_hash != original.older);
    assert(quant::improves(accepted.candidate->current, accepted.candidate->older));
    std::printf("PASS exec restart pid=%d producer=%d same_id=%s fresh_epoch=%llu "
                "current_incumbent_nmse=%.8g current_candidate_nmse=%.8g older_incumbent_nmse=%.8g older_candidate_nmse=%.8g (CPU acceptance, not resident publication)\n",
                int(getpid()), int(original.producer), accepted.id.c_str(),
                static_cast<unsigned long long>(idle.generation()),
                accepted.candidate->current.incumbent.nmse(), accepted.candidate->current.candidate.nmse(),
                accepted.candidate->older.incumbent.nmse(), accepted.candidate->older.candidate.nmse());
}
void child(const std::filesystem::path &executable, const char *mode,
           const std::filesystem::path &directory) {
    const auto pid = fork();
    assert(pid >= 0);
    if (!pid) {
        execl(executable.c_str(), executable.c_str(), mode, directory.c_str(), nullptr);
        _exit(127);
    }
    int status = 0;
    assert(waitpid(pid, &status, 0) == pid);
    assert(WIFEXITED(status) && WEXITSTATUS(status) == 0);
}
} // namespace
int main(int argc, char **argv) {
    if (argc == 3) {
        const std::filesystem::path directory = argv[2];
        const std::string mode = argv[1];
        if (mode == "produce") produce_restart_candidate(directory);
        else validate_restart(directory, mode == "corrupt", mode == "mismatch");
        return 0;
    }
    assert(argc == 1);
    const auto executable = std::filesystem::canonical("/proc/self/exe");
    const auto directory = std::filesystem::temp_directory_path() /
        ("ds41-exec-restart-" + std::to_string(getpid()));
    std::filesystem::create_directories(directory);
    child(executable, "produce", directory);
    child(executable, "validate", directory);
    child(executable, "mismatch", directory);
    child(executable, "corrupt", directory);
    std::filesystem::remove_all(directory);
}
