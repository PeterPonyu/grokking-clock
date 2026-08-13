import { withBase } from "../../lib/paths";

export default function ScalePage() {
  return (
    <section className="plate-page">
      <h2>Scale door</h2>
      <p>Index plate for the scale figure id. No ladder readouts on this sheet.</p>
      <ul>
        <li>
          <a href={withBase("/data/figs/summaries/B_scale.json")}>B_scale.json</a>
        </li>
        <li>
          <a href={withBase("/data/FIGURE-INDEX.json")}>data/FIGURE-INDEX.json</a>
        </li>
      </ul>
    </section>
  );
}
