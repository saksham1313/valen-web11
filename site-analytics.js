// Shared PostHog events for every page. PostHog itself is loaded by the inline
// snippet in each page's <head>; this file only adds click and scroll events.
// No personal data: labels are button text, ids are derived from markup.
(function () {
    'use strict';
    if (typeof window === 'undefined' || typeof document === 'undefined') return;

    function page() {
        var path = window.location.pathname.replace(/\/+$/, '');
        var slug = path.split('/').pop().replace(/\.html$/, '');
        return slug || 'index';
    }

    function capture(name, props) {
        try {
            if (window.posthog && typeof window.posthog.capture === 'function') {
                var p = props || {};
                p.page = page();
                window.posthog.capture(name, p);
            }
        } catch (e) { /* analytics must never break the page */ }
    }

    function clean(text) {
        return String(text || '').replace(/\s+/g, ' ').trim().slice(0, 60);
    }

    // Play Store links carry their placement in the install referrer
    // (utm_medium), so the click event and the Play Console report agree.
    function playPlacement(href) {
        var m = /[?&]referrer=([^&#]*)/.exec(href);
        if (!m) return 'unknown';
        var ref = decodeURIComponent(m[1]);
        var medium = /(?:^|&)utm_medium=([^&]*)/.exec(ref);
        return medium ? medium[1] : 'unknown';
    }

    document.addEventListener('click', function (e) {
        var a = e.target && e.target.closest ? e.target.closest('a[href]') : null;
        if (!a) return;
        var href = a.getAttribute('href') || '';
        var label = clean(a.getAttribute('data-cta') || a.getAttribute('aria-label') || a.textContent);
        if (href.indexOf('play.google.com/store/apps/details') !== -1) {
            var placement = playPlacement(href);
            capture('play_store_click', {
                location: a.getAttribute('data-cta') || placement,
                placement: placement,
            });
            return;
        }
        var isCta = a.hasAttribute('data-cta') || a.classList.contains('h-btn') || a.classList.contains('nav-cta');
        var url;
        try { url = new URL(href, window.location.href); } catch (err) { url = null; }
        var external = url && /^https?:$/.test(url.protocol) && url.hostname !== window.location.hostname;
        if (external) {
            capture('outbound_click', { domain: url.hostname, label: label });
        } else if (isCta) {
            capture('cta_click', { label: label, target: url ? url.pathname.replace(/\.html$/, '') : '' });
        }
    }, true);

    // FAQ <details>: which questions get opened. The id is the question's
    // position plus a short slug of its own text.
    function bindFaq() {
        var items = document.querySelectorAll('.h-faq details, .faq details, details.faq-item');
        Array.prototype.forEach.call(items, function (d, i) {
            d.addEventListener('toggle', function () {
                if (!d.open) return;
                var summary = d.querySelector('summary');
                var slug = clean(summary ? summary.textContent : '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '').slice(0, 48);
                capture('faq_opened', { question_id: 'q' + (i + 1) + (slug ? '-' + slug : ''), question_index: i + 1 });
            });
        });
    }

    // pricing_viewed: on the pricing page at load, elsewhere when a pricing
    // section first scrolls into view.
    function bindPricing() {
        if (page() === 'pricing') { capture('pricing_viewed', { trigger: 'page' }); return; }
        var section = document.getElementById('pricing');
        if (!section || !('IntersectionObserver' in window)) return;
        var io = new IntersectionObserver(function (entries) {
            if (entries.some(function (en) { return en.isIntersecting; })) {
                capture('pricing_viewed', { trigger: 'section' });
                io.disconnect();
            }
        }, { threshold: 0.3 });
        io.observe(section);
    }

    // blog_read_depth: 25/50/75/100 through the article body, once each.
    function bindReadDepth() {
        var article = document.querySelector('main article');
        if (!article || page() === 'blog') return;
        var marks = [25, 50, 75, 100];
        var sent = {};
        var ticking = false;
        function check() {
            ticking = false;
            var rect = article.getBoundingClientRect();
            var total = rect.height - window.innerHeight;
            var pct = total <= 0 ? 100 : Math.min(100, Math.max(0, (-rect.top / total) * 100));
            marks.forEach(function (m) {
                if (!sent[m] && pct >= m - 0.5) { sent[m] = true; capture('blog_read_depth', { depth: m }); }
            });
            if (sent[100]) window.removeEventListener('scroll', onScroll);
        }
        function onScroll() { if (!ticking) { ticking = true; window.requestAnimationFrame(check); } }
        window.addEventListener('scroll', onScroll, { passive: true });
    }

    function init() { bindFaq(); bindPricing(); bindReadDepth(); }
    if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
    else init();
})();
