# Copied unchanged from R1 revision_fault_jobs.py
def scada_scenarios(scope="structured_39"):
    if scope not in {"structured_39", "joint_missing_16"}:
        raise ValueError("Only the original structured_39 or joint_missing_16 scope is supported")
    scenarios = []
    for hours in (1, 4, 12, 24):
        for count in (1, 3, 6, 10):
            for channels in (("both",) if scope == "joint_missing_16" else ("power", "both")):
                scenarios.append(
                    dict(
                        name=f"missing_{channels}_{count}t_{hours}h",
                        kind="missing",
                        channels=channels,
                        turbine_count=count,
                        duration_hours=hours,
                        step_minutes=15,
                    )
                )
    if scope == "structured_39":
        for hours in (1, 4):
            for count in (1, 3):
                scenarios.append(
                    dict(
                        name=f"frozen_both_{count}t_{hours}h",
                        kind="frozen",
                        channels="both",
                        turbine_count=count,
                        duration_hours=hours,
                        step_minutes=15,
                    )
                )
        for level in (0.5, 1.0, 2.0):
            scenarios.append(
                dict(
                    name=f"wind_drift_{level:g}ms_4h",
                    kind="drift",
                    channels="wind",
                    drift_ms=level,
                    duration_hours=4,
                    turbine_count=1,
                    step_minutes=15,
                )
            )
    return scenarios
