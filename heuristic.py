WEIGHTS = {
  "vp": 100.0,

  "pips_total": 4.0,
  "pips_wheat": 1.2,
  "pips_ore": 1.2,

  "n_resources": 6.0,
  "n_distinct_nums": 2.0,
  "missing_wheat": -10.0,
  "missing_ore": -6.0,
  "has_all_5": 6.0,

  "has_3to1_port": 8.0,
  "port_2to1_pips": 2.2,
  "open_2to1_synergy": 1.0,
  "reach_0road": 0.9,
  "reach_1road": 0.45,
  "reach_2road": 0.15,

  "hand_size": 0.8,
  "over_7": -4.0,

  "knights_played": 7.0,
  "devs_in_hand": 6.0,
  "road_len": 2.5,

  "max_enemy_vp": -5.0,
  "max_enemy_pips": -1.2,
}


def h(feats):
  if feats["vp"] >= 10:
    return float("inf")

  score = 0.0
  for k, w in WEIGHTS.items():
    score += w * feats[k]

  return score
