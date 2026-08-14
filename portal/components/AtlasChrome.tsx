import { FoldedIndex } from "./FoldedIndex";
import { HandsLegend } from "./HandsLegend";
import { WarehouseFooter } from "./WarehouseFooter";

export function AtlasChrome({ children }: { children: React.ReactNode }) {
  return (
    <main className="atlas" aria-label="Regime-map slope atlas">
      <header className="atlas-head">
        <div className="masthead">
          <p className="kicker">Grokking Clock · Plate I · B_regimemap.json</p>
          <h1 className="page-title">Regime-map atlas</h1>
          <p className="deck">
            Folded index to the warehouse. Structure and provenance only — not a paper dump.
          </p>
        </div>
        <FoldedIndex />
      </header>
      <div className="atlas-body">
        <HandsLegend />
        {children}
      </div>
      <WarehouseFooter />
    </main>
  );
}
