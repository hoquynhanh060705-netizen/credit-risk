/** Signed half-up rounding so the same delta prints identically everywhere (0.01665 and 0.775809 − 0.759159 both → "+0.0167"). */
export function fmtDelta(value: number, digits = 4): string {
  const scale = 10 ** digits;
  const rounded = (Math.sign(value) * Math.round(Math.abs(value) * scale + 1e-6)) / scale;
  return `${rounded >= 0 ? '+' : '−'}${Math.abs(rounded).toFixed(digits)}`;
}

/** Tooltip explaining that ΔAUC comes from the unrounded AUCs. */
export function aucDeltaNote(championAuc: number, challengerAuc: number): string {
  return `Tính trên AUC chưa làm tròn (${challengerAuc.toFixed(6)} − ${championAuc.toFixed(6)} = ${fmtDelta(challengerAuc - championAuc, 5)})`;
}
