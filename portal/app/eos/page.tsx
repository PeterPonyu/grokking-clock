import { withBase } from "../../lib/paths";

export default function EosPage() {
  return (
    <section className="plate-page">
      <h2>EOS door</h2>
      <p>Index plate for the EOS figure id. No trajectories on this sheet.</p>
      <ul>
        <li>
          <a href={withBase("/data/figs/summaries/B_eos.json")}>B_eos.json</a>
        </li>
        <li>
          <a href={withBase("/data/FIGURE-INDEX.json")}>data/FIGURE-INDEX.json</a>
        </li>
      </ul>
    </section>
  );
}
