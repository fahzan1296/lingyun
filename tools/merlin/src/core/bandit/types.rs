use crate::metrics::SymptomVector;

/// Discrete intervention actions across the 4 control planes of Merlin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Action {
    /// Control baseline (no intervention) used as the paired branch in Micro-Branching.
    ControlBaseline,
    /// Optimizer & Hyperparameter Plane: reduce learning rate by 0.5x.
    DecayLrHalf,
    /// Optimizer & Hyperparameter Plane: tighten gradient clipping threshold.
    TightenGradClip,
    /// Data & Curriculum Plane: roll back curriculum difficulty / filter hard samples.
    CurriculumRewind,
    /// Model & Quantization Plane: recalibrate QAT / int8 quantization ranges.
    QatRecalibrate,
    /// Lifecycle & Branching Plane: rollback to last verified snapshot with jittered seed.
    SnapshotRollback,
}

impl Action {
    /// Active intervention arms (paired against `ControlBaseline` during Micro-Branching).
    pub const INTERVENTIONS: [Action; 5] = [
        Action::DecayLrHalf,
        Action::TightenGradClip,
        Action::CurriculumRewind,
        Action::QatRecalibrate,
        Action::SnapshotRollback,
    ];

    /// All actions including `ControlBaseline`.
    pub const ALL: [Action; 6] = [
        Action::ControlBaseline,
        Action::DecayLrHalf,
        Action::TightenGradClip,
        Action::CurriculumRewind,
        Action::QatRecalibrate,
        Action::SnapshotRollback,
    ];

    /// Encodes the action as a compact 1-byte wire identifier.
    #[inline]
    pub const fn as_u8(self) -> u8 {
        match self {
            Action::ControlBaseline => 0,
            Action::DecayLrHalf => 1,
            Action::TightenGradClip => 2,
            Action::CurriculumRewind => 3,
            Action::QatRecalibrate => 4,
            Action::SnapshotRollback => 5,
        }
    }

    /// Decodes a 1-byte wire identifier into an `Action`.
    #[inline]
    pub const fn from_u8(code: u8) -> Option<Self> {
        match code {
            0 => Some(Action::ControlBaseline),
            1 => Some(Action::DecayLrHalf),
            2 => Some(Action::TightenGradClip),
            3 => Some(Action::CurriculumRewind),
            4 => Some(Action::QatRecalibrate),
            5 => Some(Action::SnapshotRollback),
            _ => None,
        }
    }
}

/// Discrete context key `(primary_symptom_idx, active_bitmask)` (Section 5.2).
/// `active_mask == 0xFF` represents the marginal `(primary, ANY)` backoff key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ContextKey {
    pub primary: u8,
    pub active_mask: u8,
}

impl ContextKey {
    pub const ANY_MASK: u8 = 0xFF;

    /// Maps continuous `s_t in [0, 1]^4` to `(primary, active_mask)` using activation threshold.
    pub fn from_symptoms(symptoms: &SymptomVector, active_threshold: f64) -> Self {
        let arr = symptoms.as_array();
        let mut primary: u8 = 0;
        let mut best_val = -1.0_f64;
        let mut mask: u8 = 0;
        for (i, &v) in arr.iter().enumerate() {
            if v > best_val {
                best_val = v;
                primary = i as u8;
            }
            if v >= active_threshold {
                mask |= 1 << i;
            }
        }
        Self {
            primary,
            active_mask: mask,
        }
    }

    #[inline]
    pub const fn marginal_any(self) -> Self {
        Self {
            primary: self.primary,
            active_mask: Self::ANY_MASK,
        }
    }
}

/// Conditional outcome of a Micro-Branching evaluation episode (Section 6.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EpisodeOutcome {
    /// Both candidate and control baseline completed; reward computed from anchor delta.
    Completed { anchor_delta: f64 },
    /// Only the candidate branch timed out: apply penalty `-p_to` (`0 < p_to < p_rb`).
    CandidateTimeout { penalty_to: f64 },
    /// Both candidate and control baseline timed out (host stall): ignore episode completely.
    HostStallIgnored,
}
