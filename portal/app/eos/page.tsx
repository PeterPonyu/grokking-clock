import { withBase } from "../../lib/paths";

export default function EosPage() {
  return (
    <section className="plate-page">
      <h2>EOS</h2>
      <p>Stability-edge plate. No trajectories on this sheet.</p>
      <ul>
        <li>
          <a href={withBase("/data/figs/summaries/B_eos.json")}>B_eos.json</a>
        </li>
        <li>
          Rebuild locally: <code>python experiments/eos_tiny/run_eos.py</code>
        </li>
      </ul>
    </section>
  );
}
