import React, { useState } from 'react';

type PredictionResult = {
  prediction: string;
  confidence: number;
  proof_base64: string;
};

const getDiseaseDescription = (prediction: string) => {
  switch (prediction) {
    case 'Pneumonia':
      return "An infection that inflames the air sacs in one or both lungs, which may fill with fluid or pus. Our DenseNet model identifies this by recognizing cloudy, opaque patches (consolidations) layered across the lung fields that should otherwise appear dark and clear. Symptoms often include a persistent cough, fever, chills, and difficulty breathing. It is highly recommended to consult a pulmonologist immediately for an accurate diagnosis, targeted antibiotics, and a comprehensive respiratory care plan.";
    case 'Tuberculosis':
      return "A potentially serious infectious bacterial disease caused by Mycobacterium tuberculosis that primarily affects the lung tissues. The model detects this by locating characteristic features like cavitations (holes), fibrous scarring, or patchy infiltrates typically clustered in the upper lobes. Because TB can be highly contagious and progressively damaging, immediate medical consultation is absolutely necessary to establish a long-term, dedicated antibiotic treatment regimen and to monitor your lung health actively.";
    case 'Foreign Object':
      return "The system has detected an unexpected mass, artifact, or metallic object within the chest cavity that does not match standard human anatomy. This is flagged by the model recognizing sharp, unnatural shapes, bright high-density outlines, or foreign bodies blocking normal lung structures. Whether this is an accidentally inhaled object, a medical implant, or an obscuring artifact, immediate clinical consultation and potentially an external review are required to prevent internal damage.";
    case 'Normal':
      return "The chest X-ray appears completely clear and demonstrates healthy, unobstructed lung patterns. The deep learning network found no prominent opacities, consolidations, or significant anomalies that would indicate active respiratory disease or infection. While the current scans show a healthy respiratory system, standard preventive check-ups, maintaining good air quality exposure, and a healthy lifestyle are always recommended for long-term pulmonary health.";
    default:
      return "Analysis complete. Please consult a medical professional for a definitive diagnosis.";
  }
};

function App() {
  const [selectedImage, setSelectedImage] = useState<File | null>(null);
  const [imagePreview, setImagePreview] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [zoomedImage, setZoomedImage] = useState<string | null>(null);

  const handleImageChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedImage(file);
      setImagePreview(URL.createObjectURL(file));
      setResult(null); 
    }
  };

  const handleUpload = async () => {
    if (!selectedImage) return;

    setIsLoading(true);
    const formData = new FormData();
    formData.append('file', selectedImage);

    try {
      const response = await fetch('http://localhost:8000/predict', {
        method: 'POST',
        body: formData,
      });
      const data = await response.json();
      setResult(data);
    } catch (error) {
      console.error("Error predicting:", error);
      alert("Failed to connect to backend server. Make sure FastAPI is running!");
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-[#020617] flex flex-col items-center justify-center p-6 text-slate-100 font-sans relative overflow-hidden">
      {/* Background Decorative Orbs */}
      <div className="absolute top-0 left-1/4 w-[500px] h-[500px] bg-emerald-600/20 rounded-full mix-blend-screen filter blur-[120px] pointer-events-none transition-transform duration-1000 animate-pulse"></div>
      <div className="absolute bottom-0 right-1/4 w-[600px] h-[600px] bg-blue-600/20 rounded-full mix-blend-screen filter blur-[150px] pointer-events-none transition-transform duration-1000 animate-bounce"></div>

      <div className="max-w-5xl w-full relative z-10">
        <header className="text-center md:mb-16 mb-10 mt-8 md:mt-0">
          <h1 className="text-6xl md:text-7xl font-extrabold text-transparent bg-clip-text bg-gradient-to-br from-white via-slate-200 to-slate-500 mb-6 tracking-tighter drop-shadow-sm">
            PULMO<span className="text-transparent bg-clip-text bg-gradient-to-r from-emerald-400 to-blue-500">AI</span>
          </h1>
          <p className="text-slate-400 text-xl font-light max-w-2xl mx-auto leading-relaxed">
            Upload your chest X-ray to securely detect localized anomalies. Visualized entirely with <strong className="text-slate-200 font-medium">DenseNet121 & Grad-CAM Proof.</strong>
          </p>
        </header>

        <div className="bg-slate-900/40 backdrop-blur-2xl border border-slate-700/60 shadow-2xl rounded-[40px] p-8 lg:p-14 relative z-10 transition-all duration-700 hover:shadow-emerald-500/5">
          {!result ? (
            <div className="flex flex-col items-center justify-center space-y-8 animate-in fade-in duration-500">
               {/* Uploader UI */}
               <div className="w-full flex items-center justify-center max-w-2xl mx-auto group">
                <label className="flex flex-col items-center justify-center w-full h-[400px] border-[3px] border-slate-700/80 border-dashed rounded-[32px] cursor-pointer bg-slate-800/20 hover:bg-slate-800/60 hover:border-emerald-500/70 transition-all duration-500 relative overflow-hidden">
                  <div className="absolute inset-0 w-full h-full pointer-events-none rounded-[32px] bg-gradient-to-b from-transparent to-slate-900/40 opacity-50"></div>
                  
                  <div className="flex flex-col items-center justify-center pt-5 pb-6 relative z-10 w-full h-full p-4">
                    {imagePreview ? (
                      <img src={imagePreview} alt="Preview" className="h-[320px] w-auto max-w-full object-contain rounded-[24px] shadow-2xl ring-1 ring-slate-700/50 bg-slate-950/50" />
                    ) : (
                      <>
                        <div className="w-24 h-24 mb-6 rounded-full bg-slate-800 flex items-center justify-center group-hover:bg-emerald-500/10 group-hover:text-emerald-400 group-hover:scale-110 transition-all duration-300 ring-1 ring-slate-700/50 shadow-inner">
                          <svg className="w-10 h-10 text-slate-400 group-hover:text-emerald-400 transition-colors" aria-hidden="true" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 20 16">
                              <path stroke="currentColor" strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M13 13h3a3 3 0 0 0 0-6h-.025A5.56 5.56 0 0 0 16 6.5 5.5 5.5 0 0 0 5.207 5.021C5.137 5.017 5.071 5 5 5a4 4 0 0 0 0 8h2.167M10 15V6m0 0L8 8m2-2 2 2"/>
                          </svg>
                        </div>
                        <h3 className="mb-2 text-2xl font-semibold text-slate-200 tracking-tight">Upload Chest X-Ray</h3>
                        <p className="text-sm font-medium text-slate-500 mb-6 max-w-sm text-center">PNG, JPG or JPEG. Your image is processed locally and not stored to disk for analysis.</p>
                      </>
                    )}
                  </div>
                  <input id="dropzone-file" type="file" className="hidden" accept="image/*" onChange={handleImageChange} />
                </label>
              </div>

              {selectedImage && (
                <button 
                  onClick={handleUpload}
                  disabled={isLoading}
                  className="mt-6 w-full max-w-md px-10 py-5 bg-emerald-500 hover:bg-emerald-400 rounded-2xl font-bold text-white shadow-[0_0_30px_rgba(16,185,129,0.3)] disabled:opacity-50 disabled:cursor-wait transform hover:-translate-y-1 transition-all duration-300 active:translate-y-0 disabled:transform-none text-xl tracking-wide flex items-center justify-center gap-3 relative overflow-hidden group"
                >
                  {isLoading ? (
                    <>
                      <svg className="animate-spin -ml-1 mr-3 h-6 w-6 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                      </svg>
                      Analyzing Anomaly...
                    </>
                  ) : (
                    <>
                      <div className="absolute inset-0 w-full h-full pointer-events-none rounded-[32px] bg-gradient-to-r from-transparent via-white/20 to-transparent -translate-x-[150%] skew-x-[-20deg] group-hover:transition-transform group-hover:duration-700 group-hover:translate-x-[150%]"></div>
                      <svg className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                        <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2.5" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                      </svg>
                      Predict Disease with AI
                    </>
                  )}
                </button>
              )}
            </div>
          ) : (
            // Results View
             <div className="flex flex-col animate-in fade-in duration-700">
               <div className="grid grid-cols-1 xl:grid-cols-2 gap-12 lg:gap-16">
                  {/* Left Column: Visual Proof */}
                  <div className="flex flex-col lg:border-r border-slate-700/50 pr-0 xl:pr-12">
                     <div className="flex items-center gap-3 mb-8">
                         <div className="p-3 rounded-xl bg-blue-500/10 text-blue-400 shadow-inner ring-1 ring-blue-500/20">
                            <svg className="w-6 h-6" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                               <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
                               <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M2.458 12C3.732 7.943 7.523 5 12 5c4.478 0 8.268 2.943 9.542 7-1.274 4.057-5.064 7-9.542 7-4.477 0-8.268-2.943-9.542-7z" />
                            </svg>
                         </div>
                         <h3 className="text-2xl font-bold text-slate-200 tracking-tight">Visual Proof Output</h3>
                     </div>

                     <div className="grid grid-cols-2 gap-4 sm:gap-6 relative group">
                        <div 
                          className="flex flex-col relative z-20 cursor-zoom-in hover:scale-105 transition-transform duration-300" 
                          onClick={() => setZoomedImage(imagePreview!)}
                        >
                           <span className="absolute top-4 left-4 z-30 px-3 py-1 bg-black/60 backdrop-blur-md rounded-lg text-xs font-semibold text-slate-200 tracking-wider pointer-events-none">RAW INPUT</span>
                           <img src={imagePreview!} alt="Original" className="rounded-2xl border border-slate-700 shadow-xl object-cover aspect-square w-full" />
                        </div>
                        <div 
                          className="flex flex-col relative z-20 cursor-zoom-in hover:scale-105 transition-transform duration-300" 
                          onClick={() => setZoomedImage(`data:image/jpeg;base64,${result.proof_base64}`)}
                        >
                           <span className="absolute top-4 left-4 z-30 px-3 py-1 bg-blue-500/80 backdrop-blur-md rounded-lg shadow-lg text-xs font-bold text-white tracking-wider flex items-center gap-2 pointer-events-none">
                              <span className="w-2 h-2 rounded-full bg-white animate-pulse"></span>
                              GRAD-CAM
                           </span>
                           <img src={`data:image/jpeg;base64,${result.proof_base64}`} alt="Grad-CAM" className="rounded-2xl border border-blue-500/40 shadow-[0_0_20px_rgba(59,130,246,0.3)] object-cover aspect-square w-full mix-blend-screen" />
                        </div>
                     </div>

                     <div className="mt-8 text-slate-300 text-[15px] leading-relaxed bg-slate-800/40 p-5 rounded-xl border border-slate-700/50 shadow-inner border-l-4 border-l-blue-500 flex flex-col gap-2">
                        <div className="text-blue-400 font-bold uppercase tracking-wider text-xs mb-1">Diagnostic Detail</div>
                        <p>{getDiseaseDescription(result.prediction)}</p>
                     </div>
                  </div>

                  {/* Right Column: Analytics Data */}
                  <div className="flex flex-col justify-center">
                     <div className="inline-flex items-center gap-2 px-4 py-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 mb-6 self-start">
                        <svg className="w-5 h-5 text-emerald-400" fill="none" viewBox="0 0 24 24" stroke="currentColor">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                        </svg>
                        <span className="text-emerald-400 font-bold tracking-widest uppercase text-sm">Classification Complete</span>
                     </div>
                     
                     <p className="text-slate-400 text-lg font-medium tracking-wide mb-2 uppercase">Detected Label</p>
                     
                     <div className="flex items-baseline gap-4 mb-8">
                        <h2 className="text-4xl md:text-5xl font-black text-transparent bg-clip-text bg-gradient-to-br from-white to-slate-400 drop-shadow-lg tracking-tight uppercase w-full">
                           {result.prediction}
                        </h2>
                     </div>

                     <div className="mb-12 p-6 rounded-2xl bg-slate-800/40 border border-slate-700/50 shadow-inner">
                        <div className="flex justify-between items-end mb-4">
                           <p className="text-slate-300 font-semibold tracking-wide flex items-center gap-2">
                             Network Confidence Score
                           </p>
                           <p className="text-3xl font-bold text-emerald-400">{result.confidence.toFixed(2)}<span className="text-xl text-emerald-500/50">%</span></p>
                        </div>
                        <div className="w-full h-4 bg-slate-900 rounded-full border border-slate-700/50 overflow-hidden shadow-inner">
                           {/* Animated Progress Bar */}
                           <div 
                              className="h-full bg-gradient-to-r from-emerald-500 to-emerald-300 rounded-full shadow-[0_0_15px_rgba(52,211,153,0.8)] relative" 
                              style={{ width: '0%', animation: `growBar 1s ease-out forwards` }}
                           >
                              <style>
                                {`
                                  @keyframes growBar {
                                    from { width: 0%; }
                                    to { width: ${result.confidence}%; }
                                  }
                                `}
                              </style>
                           </div>
                        </div>
                        <p className="text-sm font-medium text-slate-500 mt-4 leading-relaxed">
                          The DenseNet121 architecture is {result.confidence.toFixed(1)}% confident in this prediction based on the spatial regions highlighted in the visual proof map.
                        </p>
                     </div>
                     
                     <button onClick={() => {setResult(null); setSelectedImage(null); setImagePreview(null);}} className="w-full px-8 py-5 rounded-2xl border-2 border-slate-700 bg-slate-800/30 hover:bg-slate-700/60 font-bold text-slate-300 hover:text-white transition-all duration-300 ring-offset-2 ring-offset-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-500 active:bg-slate-800 text-lg shadow-xl uppercase tracking-widest">
                       Upload Another Scan
                     </button>
                  </div>
               </div>
             </div>
          )}
        </div>
      </div>

      {/* Fullscreen Image Modal */}
      {zoomedImage && (
        <div 
          className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-slate-950/90 backdrop-blur-xl animate-in fade-in duration-300 cursor-zoom-out"
          onClick={() => setZoomedImage(null)}
        >
          <div className="relative max-w-[90vw] max-h-[90vh]">
            <img 
              src={zoomedImage} 
              alt="Zoomed Graphic" 
              className="rounded-xl shadow-2xl object-contain w-full h-full max-h-[85vh] ring-1 ring-slate-600 transition-transform duration-500 scale-100 cursor-default"
              onClick={(e) => e.stopPropagation()}
            />
            <button 
              className="absolute -top-12 right-0 md:-right-12 text-slate-400 hover:text-white p-2 transition-colors focus:outline-none"
              onClick={(e) => { e.stopPropagation(); setZoomedImage(null); }}
            >
              <svg className="w-10 h-10 drop-shadow-lg" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M6 18L18 6M6 6l12 12" />
              </svg>
            </button>
          </div>
        </div>
      )}

    </div>
  );
}

export default App;
