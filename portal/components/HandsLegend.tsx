import Link from "next/link";

const HANDS = [
  {
    id: "precision",
    title: "Precision",
    gloss: "number format",
    icon: "clock",
    href: "/",
  },
  {
    id: "objective",
    title: "Objective",
    gloss: "loss function",
    icon: "target",
    href: "/methods/",
  },
  {
    id: "lambda",
    title: "λ",
    gloss: "weight decay",
    icon: "lambda",
    href: "/slopes/",
  },
  {
    id: "optimizer",
    title: "Optimizer",
    gloss: "update rule",
    icon: "gear",
    href: "/eos/",
  },
] as const;

function HandIcon({ kind }: { kind: (typeof HANDS)[number]["icon"] }) {
  switch (kind) {
    case "clock":
      return (
        <svg className="hand-icon" viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="12" cy="12" r="8.2" fill="none" stroke="currentColor" strokeWidth="1.4" />
          <path
            d="M12 7.2v5.1l3.2 1.7"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.4"
            strokeLinecap="round"
          />
        </svg>
      );
    case "target":
      return (
        <svg className="hand-icon" viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="12" cy="12" r="8.2" fill="none" stroke="currentColor" strokeWidth="1.3" />
          <circle cx="12" cy="12" r="5.1" fill="none" stroke="currentColor" strokeWidth="1.3" />
          <circle cx="12" cy="12" r="2" fill="currentColor" />
        </svg>
      );
    case "lambda":
      return (
        <svg className="hand-icon" viewBox="0 0 24 24" aria-hidden="true">
          <text
            x="12"
            y="19"
            textAnchor="middle"
            fontSize="22"
            fontFamily="Source Serif 4, serif"
            fill="currentColor"
          >
            λ
          </text>
        </svg>
      );
    case "gear":
      return (
        <svg className="hand-icon" viewBox="0 0 24 24" aria-hidden="true">
          <path
            d="M9.2 4.2h5.6l.8 2.2 2.2.8v5.6l-2.2.8-.8 2.2H9.2l-.8-2.2-2.2-.8V7.2l2.2-.8z"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.3"
            strokeLinejoin="round"
          />
          <circle cx="12" cy="12" r="2.4" fill="none" stroke="currentColor" strokeWidth="1.3" />
        </svg>
      );
    default: {
      const _exhaustive: never = kind;
      return _exhaustive;
    }
  }
}

export function HandsLegend() {
  return (
    <aside className="hands" aria-label="Training factors">
      <h2 className="hands-label">Factors</h2>
      <div className="hands-rule" />
      {HANDS.map((hand) => (
        <Link className="hand" key={hand.id} href={hand.href}>
          <HandIcon kind={hand.icon} />
          <div>
            <h3>{hand.title}</h3>
            <p>{hand.gloss}</p>
          </div>
        </Link>
      ))}
    </aside>
  );
}
