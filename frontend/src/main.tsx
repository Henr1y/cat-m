import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import './styles.css';

// Load vendored offline model-viewer custom element served by FastAPI /static/vendor/
if (!document.querySelector('script[data-model-viewer]')) {
  const s = document.createElement('script');
  s.type = 'module';
  s.src = '/static/vendor/model-viewer.min.js';
  s.setAttribute('data-model-viewer', 'true');
  document.head.appendChild(s);
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
