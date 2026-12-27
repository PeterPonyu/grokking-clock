"use client";

import { useEffect, useState } from "react";
import type { SciencePlate } from "../lib/science";

type DoorId = "regimes" | "slopes" | "eos" | "scale";

/* The four basins, placed in percent of the map so that their labels keep their size on a phone. */
const BASINS: { id: DoorId; name: string; note: string; x: number; y: number }[] = [
  { id: "regimes", name: "Regimes", note: "by factor", x: 46, y: 24 },
  { id: "slopes", name: "Slopes", note: "delay and λ", x: 80, y: 21 },
  { id: "eos", name: "EOS", note: "stability edge", x: 87, y: 52 },
  { id: "scale", name: "Scale", note: "capacity ladder", x: 32, y: 87 },
];

export function RegimePlane({
  plates,
}: {
  plates: Record<DoorId, SciencePlate>;
}) {
  const [door, setDoor] = useState<DoorId>("regimes");
  const plate = plates[door];

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") setDoor("regimes");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  return (
    <figure className="regime-plane" aria-label="Map of the four parts">
      <div className="map">
        <svg viewBox="30 105 950 512" preserveAspectRatio="none" aria-hidden="true">
          <g className="contours" data-on={door}>
            <path
              className="c1"
              d="M70 470 C 120 390, 190 340, 280 330 C 390 318, 470 350, 520 410 C 580 480, 560 540, 470 560 C 360 585, 200 560, 110 510 C 80 490, 55 500, 70 470 Z"
            />
            <g className="basin-regimes">
              <path d="M150 250 C 230 160, 340 120, 460 130 C 600 142, 720 190, 790 250 C 870 320, 900 410, 840 470 C 760 550, 620 575, 500 560 C 360 542, 220 490, 160 400 C 125 340, 110 300, 150 250 Z" />
              <path d="M210 240 C 280 170, 390 145, 500 155 C 620 168, 710 215, 755 275 C 805 345, 800 415, 740 455 C 660 510, 540 520, 430 500 C 310 478, 220 410, 200 330 C 190 290, 185 265, 210 240 Z" />
              <path d="M270 245 C 330 190, 430 175, 520 188 C 620 204, 680 245, 705 300 C 732 360, 710 415, 650 445 C 575 480, 470 478, 390 450 C 310 420, 255 350, 255 300 C 255 270, 250 260, 270 245 Z" />
              <path d="M340 250 C 390 210, 470 205, 540 220 C 610 236, 650 275, 658 320 C 666 365, 635 405, 575 422 C 510 440, 430 428, 385 390 C 340 352, 325 300, 340 250 Z" />
              <path
                className="deep"
                d="M400 268 C 440 240, 500 242, 545 262 C 585 280, 600 312, 590 345 C 578 380, 530 398, 485 392 C 440 386, 400 350, 396 315 C 392 290, 385 280, 400 268 Z"
              />
              <ellipse cx="470" cy="318" rx="36" ry="24" />
            </g>
            <g className="basin-slopes">
              <ellipse cx="790" cy="210" rx="118" ry="86" />
              <ellipse cx="790" cy="210" rx="82" ry="58" />
              <ellipse className="deep" cx="790" cy="208" rx="48" ry="32" />
            </g>
            <g className="basin-eos">
              <ellipse cx="890" cy="355" rx="70" ry="92" />
              <ellipse className="deep" cx="892" cy="350" rx="42" ry="58" />
            </g>
            <g className="basin-scale">
              <path
                className="deep"
                d="M180 500 C 250 455, 360 450, 455 478 C 530 500, 575 545, 520 575 C 450 610, 300 595, 220 555 C 175 532, 150 520, 180 500 Z"
              />
            </g>
          </g>
        </svg>
        <div className="basins" role="group" aria-label="Parts of the map">
          {BASINS.map((b) => (
            <button
              key={b.id}
              type="button"
              className="basin"
              aria-pressed={door === b.id}
              style={{ left: `${b.x}%`, top: `${b.y}%` }}
              onClick={() => setDoor(b.id)}
            >
              <span className="basin-label">{b.name}</span>
              <span className="basin-note">{b.note}</span>
            </button>
          ))}
        </div>
      </div>
      <section className="plate-inset" aria-label="Panels of the selected part" aria-live="polite">
        <h2>{plate.title}</h2>
        <p>{plate.note}</p>
        <ol className="plate-questions">
          {plate.panels.map((panel) => (
            <li key={`${plate.id}-${panel.title}`}>
              <strong>{panel.title}</strong>
              <span>{panel.question}</span>
            </li>
          ))}
        </ol>
        <p className="drawn">Schematic map of the four parts of the study.</p>
      </section>
    </figure>
  );
}
