import { AtlasFooter } from "./AtlasFooter";
import { FoldedIndex } from "./FoldedIndex";
import { HandsLegend } from "./HandsLegend";

export function AtlasChrome({ children }: { children: React.ReactNode }) {
  return (
    <main className="atlas" aria-label="Regime-map slope atlas">
      <header className="atlas-head">
        <div className="masthead">
          <p className="kicker">Grokking Clock · four-hand delay map</p>
          <h1 className="page-title">Regime-map atlas</h1>
          <p className="deck">
            Delay as a map. Precision, objective, λ, and optimizer are the hands.
            Folded plates open Regimes, Slopes, EOS, Scale, Methods, and a rebuild
            path.
          </p>
        </div>
        <FoldedIndex />
      </header>
      <div className="atlas-body">
        <HandsLegend />
        {children}
      </div>
      <AtlasFooter />
    </main>
  );
}
