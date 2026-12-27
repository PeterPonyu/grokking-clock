import type { SciencePlate as Plate } from "../lib/science";

export function SciencePlate({ plate }: { plate: Plate }) {
  return (
    <section className="plate-page" aria-labelledby={`${plate.id}-title`}>
      <h2 id={`${plate.id}-title`}>{plate.title}</h2>
      <p>{plate.note}</p>
      <ol className="science-plate">
        {plate.panels.map((panel) => (
          <li className="science-cell" key={`${plate.id}-${panel.title}`}>
            <h3>{panel.title}</h3>
            <p>{panel.question}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}
