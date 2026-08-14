export default function ReproducePage() {
  return (
    <section className="plate-page">
      <h2>Rebuild</h2>
      <p>
        Reproduce means rebuild: clone the archive, re-run a seeded study, and
        compare against the committed result logs.
      </p>
      <ul>
        <li>
          Clone{" "}
          <a href="https://github.com/PeterPonyu/grokking-clock">
            https://github.com/PeterPonyu/grokking-clock
          </a>
        </li>
        <li>
          Re-run a study: <code>python experiments/&lt;study&gt;/run_*.py</code>
        </li>
        <li>
          Numerics: <code>python experiments/grok_numerics/run_numerics.py</code>
        </li>
        <li>
          EOS: <code>python experiments/eos_tiny/run_eos.py</code>
        </li>
        <li>
          Scale ladder:{" "}
          <code>python experiments/tools/run_20260707_scaleladder.py</code>
        </li>
        <li>
          Archival binaries: concept DOI{" "}
          <a href="https://doi.org/10.5281/zenodo.21020326">10.5281/zenodo.21020326</a>
        </li>
      </ul>
    </section>
  );
}
