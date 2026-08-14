import { withBase } from "../../lib/paths";

export default function ScalePage() {
  return (
    <section className="plate-page">
      <h2>Scale</h2>
      <p>Four-rung capacity ladder. No ladder readouts on this sheet.</p>
      <ul>
        <li>
          <a href={withBase("/data/figs/summaries/B_scale.json")}>B_scale.json</a>
        </li>
        <li>
          Rebuild locally:{" "}
          <code>python experiments/tools/run_20260707_scaleladder.py</code>
        </li>
      </ul>
    </section>
  );
}
