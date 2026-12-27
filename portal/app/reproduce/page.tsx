import { SciencePlate } from "../../components/SciencePlate";
import { head } from "../../lib/head";
import { loadPlate } from "../../lib/science";

export const metadata = head("/reproduce/", "Reproduction · Grokking clock", "Runners, seeds, result logs and archive of the grokking clock.");

export default function ReproducePage() {
  return <SciencePlate plate={loadPlate("rebuild")} />;
}
