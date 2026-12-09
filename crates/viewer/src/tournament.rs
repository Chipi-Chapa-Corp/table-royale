#[derive(Clone, Debug)]
pub struct BracketMatch {
    pub fighter_a: Option<usize>,
    pub fighter_b: Option<usize>,
    pub winner: Option<usize>,
    pub reason: Option<String>,
}

#[derive(Clone, Debug)]
pub struct TournamentState {
    pub size: usize,
    pub selected: Vec<usize>,
    pub rounds: Vec<Vec<BracketMatch>>,
    pub active_bout: Option<(usize, usize)>,
    pub champion: Option<usize>,
    pub started: bool,
}

impl Default for TournamentState {
    fn default() -> Self {
        Self {
            size: 8,
            selected: vec![0, 3, 5, 6, 7, 10, 11, 14],
            rounds: Vec::new(),
            active_bout: None,
            champion: None,
            started: false,
        }
    }
}

impl TournamentState {
    pub fn set_size(&mut self, new_size: usize) {
        self.size = if new_size == 4 { 4 } else { 8 };
        self.selected.truncate(self.size);
        self.started = false;
        self.rounds.clear();
        self.active_bout = None;
        self.champion = None;
    }

    pub fn toggle_entrant(&mut self, idx: usize) {
        if self.started {
            return;
        }
        if let Some(pos) = self.selected.iter().position(|&x| x == idx) {
            self.selected.remove(pos);
        } else if self.selected.len() < self.size {
            self.selected.push(idx);
        }
    }

    pub fn start_bracket(&mut self) -> bool {
        if self.selected.len() != self.size {
            return false;
        }
        let mut rounds = Vec::new();
        let r0: Vec<BracketMatch> = self
            .selected
            .chunks_exact(2)
            .map(|pair| BracketMatch {
                fighter_a: Some(pair[0]),
                fighter_b: Some(pair[1]),
                winner: None,
                reason: None,
            })
            .collect();
        rounds.push(r0);

        let mut count = self.size / 4;
        while count >= 1 {
            rounds.push(
                (0..count)
                    .map(|_| BracketMatch {
                        fighter_a: None,
                        fighter_b: None,
                        winner: None,
                        reason: None,
                    })
                    .collect(),
            );
            count /= 2;
        }

        self.rounds = rounds;
        self.active_bout = Some((0, 0));
        self.champion = None;
        self.started = true;
        true
    }

    pub fn reset(&mut self) {
        self.started = false;
        self.rounds.clear();
        self.active_bout = None;
        self.champion = None;
    }

    pub fn next_playable_bout(&self) -> Option<(usize, usize, usize, usize)> {
        for (r_idx, round) in self.rounds.iter().enumerate() {
            for (m_idx, m) in round.iter().enumerate() {
                if m.winner.is_none() {
                    if let (Some(a), Some(b)) = (m.fighter_a, m.fighter_b) {
                        return Some((r_idx, m_idx, a, b));
                    }
                }
            }
        }
        None
    }

    pub fn bout_label(&self, r_idx: usize, m_idx: usize) -> String {
        let total_rounds = self.rounds.len();
        if total_rounds == 0 {
            return String::new();
        }
        if r_idx + 1 == total_rounds {
            "GRAND FINAL".to_string()
        } else if r_idx + 2 == total_rounds {
            format!("SEMIFINAL {}/2", m_idx + 1)
        } else {
            format!("QUARTERFINAL {}/{}", m_idx + 1, self.rounds[r_idx].len())
        }
    }

    pub fn record_bout_winner(&mut self, r_idx: usize, m_idx: usize, winner_idx: usize, reason: String) {
        if r_idx >= self.rounds.len() || m_idx >= self.rounds[r_idx].len() {
            return;
        }
        self.rounds[r_idx][m_idx].winner = Some(winner_idx);
        self.rounds[r_idx][m_idx].reason = Some(reason);

        if r_idx + 1 < self.rounds.len() {
            let next_m = m_idx / 2;
            if m_idx % 2 == 0 {
                self.rounds[r_idx + 1][next_m].fighter_a = Some(winner_idx);
            } else {
                self.rounds[r_idx + 1][next_m].fighter_b = Some(winner_idx);
            }
        } else {
            self.champion = Some(winner_idx);
        }

        self.active_bout = self.next_playable_bout().map(|(r, m, _, _)| (r, m));
    }
}
