import { Route, Routes } from "react-router-dom";
import { AppShell } from "./components/layout/AppShell";
import CommandCentre from "./pages/CommandCentre";
import ImageIntelligence from "./pages/ImageIntelligence";
import VideoIntelligence from "./pages/VideoIntelligence";
import ClaimVerification from "./pages/ClaimVerification";
import VisualGrounding from "./pages/VisualGrounding";
import SegmentationIntelligence from "./pages/SegmentationIntelligence";
import CounterfactualLab from "./pages/CounterfactualLab";
import UncertaintyLab from "./pages/UncertaintyLab";
import StressTestingLab from "./pages/StressTestingLab";
import HallucinationPrevention from "./pages/HallucinationPrevention";
import EvidenceExplorer from "./pages/EvidenceExplorer";
import DatasetIntelligence from "./pages/DatasetIntelligence";
import AnnotationStudio from "./pages/AnnotationStudio";
import ResearchLab from "./pages/ResearchLab";
import HallusionBench from "./pages/HallusionBench";
import HalluSegBench from "./pages/HalluSegBench";
import ModelRegistry from "./pages/ModelRegistry";
import AnalysisHistory from "./pages/AnalysisHistory";
import SettingsPage from "./pages/Settings";
import NotFound from "./pages/NotFound";

export default function App() {
  return (
    <Routes>
      <Route element={<AppShell />}>
        <Route path="/" element={<CommandCentre />} />
        <Route path="/image" element={<ImageIntelligence />} />
        <Route path="/video" element={<VideoIntelligence />} />
        <Route path="/claim" element={<ClaimVerification />} />
        <Route path="/grounding" element={<VisualGrounding />} />
        <Route path="/segmentation" element={<SegmentationIntelligence />} />
        <Route path="/counterfactual" element={<CounterfactualLab />} />
        <Route path="/uncertainty" element={<UncertaintyLab />} />
        <Route path="/stress" element={<StressTestingLab />} />
        <Route path="/prevention" element={<HallucinationPrevention />} />
        <Route path="/evidence" element={<EvidenceExplorer />} />
        <Route path="/datasets" element={<DatasetIntelligence />} />
        <Route path="/annotation" element={<AnnotationStudio />} />
        <Route path="/research" element={<ResearchLab />} />
        <Route path="/hallusionbench" element={<HallusionBench />} />
        <Route path="/hallusegbench" element={<HalluSegBench />} />
        <Route path="/models" element={<ModelRegistry />} />
        <Route path="/history" element={<AnalysisHistory />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="*" element={<NotFound />} />
      </Route>
    </Routes>
  );
}
