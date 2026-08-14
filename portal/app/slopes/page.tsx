import { withBase } from "../../lib/paths";

export default function SlopesPage() {
  return (
    <section className="plate-page">
      <h2>Slopes</h2>
      <p>
        Delay-vs-λ slope plate. Opens the metaslope summary. No fitted table on
        this sheet.
      </p>
      <ul>
        <li>
          <a href={withBase("/data/figs/summaries/B_metaslope.json")}>B_metaslope.json</a>
        </li>
        <li>
          Rebuild locally: <code>python experiments/grok_numerics/run_numerics.py</code>
        </li>
      </ul>
    </section>
  );
}
