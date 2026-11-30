// Copy this file to config.js and fill in your deployed AWS HTTP API Gateway URL.
// Leave API_BASE_URL empty ("") to run in Local Demo Preview Mode using ./demo_cache/.
window.WILDFIRE_CONFIG = {
  API_BASE_URL: "https://<YOUR_API_ID>.execute-api.<AWS_REGION>.amazonaws.com",
  DEMO_MODE: false,
  ALERT_THRESHOLD_HA: 10.0,
};
