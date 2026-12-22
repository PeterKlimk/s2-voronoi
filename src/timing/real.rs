use std::time::{Duration, Instant};

/// Low-frequency wall-clock timer for whole-pipeline boundaries.
pub(crate) struct Timer(Instant);

impl Timer {
    #[inline]
    pub(crate) fn start() -> Self {
        Self(Instant::now())
    }

    #[inline]
    pub(crate) fn elapsed(&self) -> Duration {
        self.0.elapsed()
    }
}

const PHASES: [&str; 5] = [
    "input_validation",
    "construction",
    "resolution",
    "output_remap",
    "output_validation",
];

/// Phase durations, in the order of `PHASES`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PhaseTimings {
    total: Duration,
    phases: [Duration; 5],
}

impl PhaseTimings {
    pub(crate) fn report(&self, n: usize) {
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        let total = ms(self.total);
        eprintln!("timing n={n}");
        for (name, phase) in PHASES.iter().zip(self.phases) {
            let percent = 100.0 * ms(phase) / total.max(f64::MIN_POSITIVE);
            eprintln!("  {name:<18} {:7.1}ms ({percent:4.1}%)", ms(phase));
        }
        eprintln!("  total              {total:7.1}ms");
        if std::env::var_os("VORONOI_MESH_TIMING_KV").is_some() {
            let phases: String = PHASES
                .iter()
                .zip(self.phases)
                .map(|(name, phase)| format!(" {name}_ms={:.3}", ms(phase)))
                .collect();
            eprintln!("TIMING_KV n={n} total_ms={total:.3}{phases}");
        }
    }
}

pub(crate) struct TimingBuilder {
    started: Instant,
    phases: [Duration; 5],
}

impl TimingBuilder {
    pub(crate) fn new() -> Self {
        Self {
            started: Instant::now(),
            phases: [Duration::ZERO; 5],
        }
    }
    pub(crate) fn set_input_validation(&mut self, d: Duration) {
        self.phases[0] = d;
    }
    pub(crate) fn set_construction(&mut self, d: Duration) {
        self.phases[1] = d;
    }
    pub(crate) fn set_resolution(&mut self, d: Duration) {
        self.phases[2] = d;
    }
    pub(crate) fn set_output_remap(&mut self, d: Duration) {
        self.phases[3] = d;
    }
    pub(crate) fn set_output_validation(&mut self, d: Duration) {
        self.phases[4] = d;
    }
    pub(crate) fn finish(self) -> PhaseTimings {
        PhaseTimings {
            total: self.started.elapsed(),
            phases: self.phases,
        }
    }
}
