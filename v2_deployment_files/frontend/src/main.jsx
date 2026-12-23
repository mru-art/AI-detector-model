import React from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router-dom";
import App from "./App.jsx";
import { ThemeProvider } from "./hooks/Theme.jsx";
import { ModelInfoProvider } from "./hooks/ModelInfo.jsx";
import "./index.css";

createRoot(document.getElementById("root")).render(
  <React.StrictMode>
    <ThemeProvider>
      <ModelInfoProvider>
        <BrowserRouter>
          <App />
        </BrowserRouter>
      </ModelInfoProvider>
    </ThemeProvider>
  </React.StrictMode>
);
