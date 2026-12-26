/* Shared caption connection settings for direct, replay, and HTTPS displays. */
(function (global) {
  'use strict';
  function port(location) {
    var value = new URLSearchParams(location.search).get('port');
    var number = Number(value);
    return value && /^\d+$/.test(value) && number >= 1 && number <= 65535 ? number : 8765;
  }
  function websocketUrl(location) {
    var scheme = location.protocol === 'https:' ? 'wss://' : 'ws://';
    return scheme + (location.hostname || 'localhost') + ':' + port(location);
  }
  function mobileUrl(location) {
    var url = new URL('mobile_display.html', location.href);
    url.searchParams.set('port', String(port(location)));
    return url.href;
  }
  // Keep this guard outside connect(): reconnecting to the same session keeps
  // history, while a new lang_config session ID resets it before chunk IDs repeat.
  function partialUtteranceId(message) {
    var value = message.utterance_id == null ? message.chunk_id : message.utterance_id;
    return Number.isSafeInteger(value) && value > 0 ? value : null;
  }
  function replacesPartial(message, uid) {
    return message.utterance_id == null ||
      (Number.isSafeInteger(message.utterance_id) && message.utterance_id > 0 && message.utterance_id === uid);
  }
  function sessionGuard(reset, onDiscard) {
    var session = null;
    var discarded = new Set();
    var finalized = new Set();
    var retiredThrough = 0;
    function published(uid) {
      return Number.isSafeInteger(uid) && uid > 0 && (uid <= retiredThrough || finalized.has(uid));
    }
    function rememberFinal(uid) {
      if (!Number.isSafeInteger(uid) || uid <= retiredThrough) return;
      finalized.add(uid);
      while (finalized.size > 128) {
        var oldest = Math.min.apply(null, Array.from(finalized));
        finalized.delete(oldest);
        retiredThrough = Math.max(retiredThrough, oldest);
      }
    }
    return function (message) {
      var incoming = typeof message.session_id === 'string' && message.session_id ? message.session_id : null;
      if (message.type === 'lang_config') {
        if (incoming && incoming !== session) {
          session = incoming; discarded.clear(); finalized.clear(); retiredThrough = 0; reset();
        }
        return true;
      }
      if (message.type === 'utterance_discarded') {
        // Destructive events require a known session and an explicit utterance ID.
        var uid = message.utterance_id;
        if (session && incoming === session && Number.isSafeInteger(uid) && uid > 0 && !discarded.has(uid)) {
          discarded.add(uid);
          if (onDiscard) onDiscard(uid);
        }
        return false;
      }
      var scoped = ['translation', 'translation_start', 'translation_stream', 'speaker_update', 'music_hold'];
      if (session && scoped.indexOf(message.type) >= 0 && incoming !== session) return false;
      // Final publication closes only its explicit capture identity. A numeric
      // final chunk ID may instead name another utterance's live preview.
      if (session && incoming === session && message.type === 'translation' &&
          (message.stage || 'complete') === 'complete') rememberFinal(message.utterance_id);
      // A queued preview must not resurrect an utterance after its removal.
      return !(message.type === 'translation' && message.stage === 'partial' &&
        (discarded.has(partialUtteranceId(message)) || published(partialUtteranceId(message))));
    };
  }

  // Reconnect delay: exponential backoff with jitter, so a room of phones that
  // lost Wi-Fi together does not reconnect in one burst.
  function backoffDelay(attempt, random) {
    var ceiling = Math.min(15000, 1000 * Math.pow(2, Math.min(attempt, 10)));
    return Math.round(ceiling * (0.5 + 0.5 * (random || Math.random)()));
  }
  // One link per page. It dedupes events by `seq`, asks the server for a
  // snapshot after every (re)connect, shows an offline marker, and keeps the
  // screen awake. The page keeps its last caption while offline.
  function link(options) {
    var opts = options || {};
    var doc = opts.document || (typeof document !== 'undefined' ? document : null);
    var nav = opts.navigator || (typeof navigator !== 'undefined' ? navigator : {});
    var state = {attempt: 0, lastSeq: 0, session: null, marker: null, wake: null, resync: null};
    var later = opts.setTimeout || function (fn, ms) { return setTimeout(fn, ms); };
    var RESYNC_WAIT_MS = opts.resyncWaitMs || 3000;
    // Live events with a seq wait here from `resync` until the snapshot, so a
    // live event cannot raise lastSeq above the missed finals in the snapshot.
    function endResync() {
      var pending = state.resync;
      if (!pending) return;
      state.resync = null;
      pending.queue.forEach(function (item) { accept(item.data, item.deliver); });
    }
    function showMarker(on) {
      if (!doc || !doc.body) return;
      if (!state.marker) {
        var el = doc.createElement('div');
        el.setAttribute('role', 'status');
        el.textContent = opts.offlineText || 'Offline: reconnecting';
        el.style.cssText = 'position:fixed;right:6px;bottom:4px;font:11px sans-serif;color:#fff;' +
          'background:rgba(0,0,0,.45);padding:2px 6px;border-radius:3px;opacity:.7;pointer-events:none;z-index:9999;display:none';
        doc.body.appendChild(el);
        state.marker = el;
      }
      state.marker.style.display = on ? 'block' : 'none';
    }
    function keepAwake() {
      if (!opts.wakeLock || !nav.wakeLock || !nav.wakeLock.request) return;
      if (state.wake && !state.wake.released) return;
      nav.wakeLock.request('screen').then(function (lock) { state.wake = lock; }, function () {});
    }
    if (opts.wakeLock && doc) {
      keepAwake();
      doc.addEventListener('visibilitychange', function () {
        if (doc.visibilityState === 'visible') keepAwake();
      });
    }
    // Drop events already shown; unfold a snapshot into its events.
    function accept(data, deliver) {
      if (data.type === 'lang_config') {
        if (data.session_id && data.session_id !== state.session) { state.session = data.session_id; state.lastSeq = 0; }
        deliver(data);
      } else if (data.type === 'snapshot') {
        if (data.reset) state.lastSeq = 0;
        var held = state.resync;
        state.resync = null;
        (data.events || []).forEach(function (event) { accept(event, deliver); });
        if (held) {
          state.resync = held;
          endResync();
        }
      } else if (typeof data.seq === 'number') {
        if (state.resync) { state.resync.queue.push({data: data, deliver: deliver}); return; }
        if (data.seq <= state.lastSeq) return;
        state.lastSeq = data.seq;
        deliver(data);
      } else {
        deliver(data);
      }
    }
    return {
      state: state,
      accept: accept,
      // Call from ws.onopen, after ws.onmessage is set.
      opened: function (ws) {
        state.attempt = 0;
        showMarker(false);
        var inner = ws.onmessage;
        ws.onmessage = function (evt) {
          var data;
          try { data = JSON.parse(evt.data); } catch (e) { return inner.call(ws, evt); }
          if (!data || typeof data !== 'object') return inner.call(ws, evt);
          accept(data, function (message) {
            inner.call(ws, message === data ? evt : {data: JSON.stringify(message)});
          });
        };
        var pending = state.resync = {queue: []};
        ws.send(JSON.stringify({type: 'resync', last_event_id: state.lastSeq}));
        // An old server never sends a snapshot: release the held events anyway.
        later(function () { if (state.resync === pending) endResync(); }, RESYNC_WAIT_MS);
      },
      // Call from ws.onclose with the page's connect function.
      closed: function (connect) {
        showMarker(true);
        state.resync = null;
        setTimeout(connect, backoffDelay(state.attempt++));
      },
      keepAwake: keepAwake
    };
  }
  global.StarkDisplayConnection = {link: link, backoffDelay: backoffDelay, port: port, websocketUrl: websocketUrl, mobileUrl: mobileUrl, sessionGuard: sessionGuard, partialUtteranceId: partialUtteranceId, replacesPartial: replacesPartial};
})(window);
