import { SciencePlate } from "../../components/SciencePlate";
import { loadPlate } from "../../lib/science";

export default function ReproducePage() {
  return <SciencePlate plate={loadPlate("rebuild")} />;
}
