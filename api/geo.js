// Returns the visitor's country (ISO 3166 alpha-2) from Vercel's edge header,
// so local-prices.js can show the Google Play price for that country.
// Nothing is stored or logged.
module.exports = (req, res) => {
  const country = String(req.headers['x-vercel-ip-country'] || '').toUpperCase();
  res.setHeader('Content-Type', 'application/json');
  res.setHeader('Cache-Control', 'private, no-store');
  res.end(JSON.stringify({ country: /^[A-Z]{2}$/.test(country) ? country : null }));
};
