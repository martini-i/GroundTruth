// One scale instead of a bar per class. P(stable) is only 1 − P(unstable), so the
// second bar carried no information, and the two cutoffs that decide the
// assessment lived in a footnote. Here the zones are the cutoffs: the marker
// shows where this photo landed and which band that puts it in.
export default function ScoreScale({ pUnstable, threshold, highConfidence }) {
  if (pUnstable == null || threshold == null) return null;

  const high = highConfidence ?? 0.65;
  const width = (x) => `${x * 100}%`;
  const whole = (x) => Math.round(x * 100);

  return (
    <div className="score-scale">
      <div className="score-head">
        <h3>Instability score</h3>
        <span className="score-value">{whole(pUnstable)}%</span>
      </div>
      <div
        className="score-track"
        role="img"
        aria-label={
          `Instability score ${whole(pUnstable)}%. Borderline from ${whole(threshold)}%, ` +
          `potentially unstable from ${whole(high)}%.`
        }
      >
        <span className="score-zone score-zone--stable" style={{ width: width(threshold) }} />
        <span
          className="score-zone score-zone--borderline"
          style={{ width: width(high - threshold) }}
        />
        <span className="score-zone score-zone--unstable" style={{ width: width(1 - high) }} />
        <span className="score-marker" style={{ left: width(pUnstable) }} />
      </div>
      <div className="score-labels" aria-hidden="true">
        <span style={{ width: width(threshold) }}>Stable</span>
        <span style={{ width: width(high - threshold) }}>Borderline</span>
        <span style={{ width: width(1 - high) }}>Unstable</span>
      </div>
      <p className="score-note">
        Flagged from {whole(threshold)}%, not 50%: missing an unstable slope costs more than a
        false alarm.
      </p>
    </div>
  );
}
