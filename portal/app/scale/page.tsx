import { SciencePlate } from "../../components/SciencePlate";
import { loadPlate } from "../../lib/science";

export default function ScalePage() {
  return <SciencePlate plate={loadPlate("scale")} />;
}
