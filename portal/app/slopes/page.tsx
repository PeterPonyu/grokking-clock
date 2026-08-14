import { withBase } from "../../lib/paths";

export default function SlopesPage() {
  return (
    <section className="plate-page">
      <h2>Slopes door</h2>
      <p>
        This tab is the slope plate in the folded index. It points at the warehouse
        contract, not at estimates.
      </p>
      <ul>
        <li>
          <a href={withBase("/data/figs/summaries/B_metaslope.json")}>B_metaslope.json</a>
        </li>
        <li>
          <a href={withBase("/data/FIGURE-INDEX.json")}>data/FIGURE-INDEX.json</a>
        </li>
        <li>Rebuild locally via papers/figs/PIPELINE.md</li>
      </ul>
    </section>
  );
}
