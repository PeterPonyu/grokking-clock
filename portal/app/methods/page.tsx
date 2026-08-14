import { SciencePlate } from "../../components/SciencePlate";
import { loadPlate } from "../../lib/science";

export default function MethodsPage() {
  return <SciencePlate plate={loadPlate("methods")} />;
}
