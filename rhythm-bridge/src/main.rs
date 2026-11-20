use std::fs::File;
use std::io::{self, BufReader, Write};

use rhythm_chart::CanonicalChart;
use rhythm_core::{Engine, Tick, TimedInput};
use rhythm_mode_lane::{LaneAction, LaneActionKind, LaneMode};
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
struct Step {
    now: Tick,
    lane: Option<u16>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let chart_path = std::env::args_os().nth(1).ok_or("expected a chart path")?;
    let chart: CanonicalChart = serde_json::from_reader(BufReader::new(File::open(chart_path)?))?;
    let mut engine = Engine::<LaneMode>::new_basic(&chart)?;
    let mut output = io::stdout().lock();
    for line in io::stdin().lines() {
        let step: Step = serde_json::from_str(&line?)?;
        let presses: Vec<_> = step.lane.into_iter().map(|lane| TimedInput {
            tick: step.now,
            action: LaneAction { lane, kind: LaneActionKind::Press },
        }).collect();
        let frame = engine.step_to(step.now, &presses)?;
        serde_json::to_writer(&mut output, &json!({
            "frame": frame.frame_view,
            "judges": frame.judges,
            "finished": frame.finished,
            "result": engine.finalize(),
            "replay_hash": format!("{:016x}", frame.replay_hash),
        }))?;
        writeln!(output)?;
        output.flush()?;
    }
    Ok(())
}
