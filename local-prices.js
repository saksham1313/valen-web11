// Shows Valen Pro in the visitor's local Google Play price.
// The page ships with US prices inside <span data-price="year|once">. This
// asks /api/geo for the visitor's country and swaps in the price Play charges
// there. If the lookup fails, or the country is not in the table, the US
// price stays. Keep PRICES in step with Play Console (yearly base plan and the
// lifetime purchase option). ?cc=IN previews another country.
(function () {
  // Country: [currency, yearly, lifetime]
  var PRICES = {
    US: ['USD', 14.99, 29.99],
    DZ: ['DZD', 1990, 3990], AR: ['ARS', 7460.05, 14999], AU: ['AUD', 22.99, 44.99],
    AZ: ['AZN', 24.99, 49.99], BD: ['BDT', 499, 999], BO: ['BOB', 99.99, 199.99],
    BR: ['BRL', 24.99, 49.99], CM: ['XAF', 9900, 19900], CA: ['CAD', 19.99, 39.99],
    CL: ['CLP', 4990, 9990], CO: ['COP', 13000, 26000], CR: ['CRC', 6900, 13900],
    CZ: ['CZK', 199, 399], CI: ['XOF', 9900, 19900], DK: ['DKK', 99, 199],
    EG: ['EGP', 149, 299], ET: ['ETB', 1490, 2990], GE: ['GEL', 39, 79],
    GH: ['GHS', 169, 339], GI: ['GBP', 11.99, 22.99], HK: ['HKD', 99, 199],
    HU: ['HUF', 1999, 3990], IN: ['INR', 249, 499], ID: ['IDR', 39000, 79000],
    IQ: ['IQD', 19500, 39000], IL: ['ILS', 44.9, 89.9], JP: ['JPY', 2200, 4400],
    JO: ['JOD', 10.49, 20.99], KZ: ['KZT', 6990, 13990], KE: ['KES', 399, 799],
    LI: ['CHF', 13, 26], MO: ['MOP', 119, 239], MY: ['MYR', 19.99, 29.99],
    MX: ['MXN', 79, 159], MN: ['MNT', 49000, 98000], MA: ['MAD', 149, 299],
    MM: ['MMK', 29000, 58000], NZ: ['NZD', 24.99, 49.99], NG: ['NGN', 3499, 6999],
    NO: ['NOK', 149, 299], PK: ['PKR', 499, 999], PY: ['PYG', 99000, 199000],
    PE: ['PEN', 54.9, 109.9], PH: ['PHP', 199, 399], PL: ['PLN', 19.99, 39.9],
    QA: ['QAR', 54.99, 109.99], RO: ['RON', 29.99, 49.9], RU: ['RUB', 999, 1999],
    SA: ['SAR', 29.99, 49], SN: ['XOF', 9900, 19900], RS: ['RSD', 499, 999],
    SG: ['SGD', 19.98, 39.98], ZA: ['ZAR', 69, 139], KR: ['KRW', 19900, 39000],
    LK: ['LKR', 999, 1999], SE: ['SEK', 149, 299], CH: ['CHF', 13, 26],
    TW: ['TWD', 450, 899], TZ: ['TZS', 35000, 69000], TH: ['THB', 149, 249],
    TR: ['TRY', 249, 499], UA: ['UAH', 99, 199], AE: ['AED', 29.99, 49.99],
    GB: ['GBP', 11.99, 22.99], UZ: ['UZS', 179000, 349000], VN: ['VND', 79000, 158000],
    BY: ['USD', 9.99, 19.99]
  };
  // Play's euro countries all share one price.
  'AT BE BJ BG BF CF HR CY EE FI FR GA DE GR GW IS IE IT LV LT LU ML MT MC NL NE PT SM SK SI ES TG VA'
    .split(' ').forEach(function (cc) { PRICES[cc] = ['EUR', 12.99, 24.99]; });
  // Everywhere else Play sells in US dollars at the US price, so the page's
  // own text is already right.

  var spots = document.querySelectorAll('[data-price]');
  if (!spots.length) return;

  function format(currency, amount) {
    var whole = Math.round(amount) === amount;
    try {
      return new Intl.NumberFormat('en', {
        style: 'currency', currency: currency,
        minimumFractionDigits: whole ? 0 : undefined,
        maximumFractionDigits: whole ? 0 : undefined
      }).format(amount);
    } catch (e) {
      return currency + ' ' + amount;
    }
  }

  function apply(cc) {
    var row = PRICES[cc];
    if (!row || cc === 'US') return;
    var year = format(row[0], row[1]);
    var once = format(row[0], row[2]);
    for (var i = 0; i < spots.length; i++) {
      var el = spots[i];
      el.textContent = el.getAttribute('data-price') === 'once' ? once : year;
    }
    var notes = document.querySelectorAll('[data-price-note]');
    for (var n = 0; n < notes.length; n++) {
      notes[n].textContent = 'Prices shown are Google Play\u2019s for your country.';
    }
    document.documentElement.setAttribute('data-price-country', cc);
  }

  var override = (location.search.match(/[?&]cc=([a-z]{2})\b/i) || [])[1];
  if (override) return apply(override.toUpperCase());

  var KEY = 'valen_cc';
  try {
    var saved = sessionStorage.getItem(KEY);
    if (saved) return apply(saved);
  } catch (e) {}

  fetch('/api/geo', { credentials: 'omit' })
    .then(function (r) { return r.ok ? r.json() : null; })
    .then(function (data) {
      var cc = data && data.country;
      if (!cc) return;
      try { sessionStorage.setItem(KEY, cc); } catch (e) {}
      apply(cc);
    })
    .catch(function () {});
})();
