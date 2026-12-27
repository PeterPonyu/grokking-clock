import { AtlasFooter } from "./AtlasFooter";
import { FoldedIndex } from "./FoldedIndex";
import { HandsLegend } from "./HandsLegend";

export function AtlasChrome({ children }: { children: React.ReactNode }) {
  return (
    <div className="atlas">
      <a className="skip" href="#main">
        Skip to the content
      </a>
      <header className="atlas-head">
        <div className="masthead">
          <p className="kicker">Grokking clock</p>
          <h1 className="page-title">Training factors and the grokking delay</h1>
          <p className="deck">
            In grokking, a network fits its training data first and generalizes much later.
            These pages describe how the delay depends on precision, objective, weight
            decay (λ) and optimizer.
          </p>
        </div>
        <div className="head-side">
          <FoldedIndex />
          <button className="mode" type="button" data-theme-toggle="" aria-label="Switch between light and dark">
            <svg viewBox="0 0 24 24" aria-hidden="true">
              <circle cx="12" cy="12" r="8.5" />
              <path d="M12 3.5a8.5 8.5 0 0 1 0 17z" />
            </svg>
          </button>
        </div>
      </header>
      <div className="atlas-body">
        <HandsLegend />
        <main id="main">{children}</main>
      </div>
      <AtlasFooter />
    </div>
  );
}
