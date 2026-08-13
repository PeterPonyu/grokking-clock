export default function ReproducePage() {
  return (
    <section className="plate-page">
      <h2>Reproduce</h2>
      <ul>
        <li>
          Clone{" "}
          <a href="https://github.com/PeterPonyu/grokking-clock">
            https://github.com/PeterPonyu/grokking-clock
          </a>
        </li>
        <li>
          Pointer tex <code>papers/B/main.tex</code>
        </li>
        <li>
          Figure contract <code>papers/FIGURE-INDEX.json</code> and copied{" "}
          <code>data/figures.json</code>
        </li>
        <li>Rebuild via papers/figs/PIPELINE.md</li>
        <li>
          Archival binaries: concept DOI{" "}
          <a href="https://doi.org/10.5281/zenodo.21020326">10.5281/zenodo.21020326</a>
        </li>
      </ul>
    </section>
  );
}
