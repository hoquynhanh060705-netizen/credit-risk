/** Display name of the model the API serves (WEB_PROTOTYPE_MODEL = B). Research panels keep their historical names. */
export const SERVING_MODEL_LABEL = 'LightGBM (PIT-Remediated)';
/** For tight chart labels only. */
export const SERVING_MODEL_SHORT = 'LightGBM';

/** Generated research data was written while V5 Clean was serving: drop that claim at display time (numbers untouched). */
export const asPastServing = (text: string): string =>
  text
    .replace('(đang phục vụ API)', '(phục vụ trước đây)')
    .replace('mô hình duy nhất đang phục vụ qua API', 'mô hình phục vụ qua API trước đây')
    .replace('mô hình phục vụ API (V5 Clean + Platt)', 'mô hình phục vụ API');
