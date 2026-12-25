"""Helpers of the TriviaQA timed final-v6 rounds (p111, p112): ReCal's timed step with R and max_ball_k from the preset."""
import common


def make_ours_step(old):
    """p01e-latency's timed ReCal step of module old, with R and max_ball_k from the rule instead of 100 and 50."""
    def ours_step(dataset, name, cell, budget_run, lat_file, threads, tune_budget):
        run_dir = old.root(dataset) / name
        sets = common.base_sets(cell, tune_budget, run_dir, None, len(common.block_cores("recal")), seed=0,
                                variant=old.DEEP.variant(dataset))
        sets = [f"budget={budget_run:g}" if s.startswith("budget=") else s for s in sets]
        sets += [f"timing_compose={lat_file}", f"timing_compose_every={old.compose_every()}",
                 f"timing_every={old.TIMING_EVERY}", "log_served=True"]
        return (name, common.pin_command(common.run_command([f"preset={common.PRESET}"] + sets), "recal"),
                str(run_dir / "ogreedy.json"), [])
    return ours_step
