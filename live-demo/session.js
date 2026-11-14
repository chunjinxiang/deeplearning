/* Transport lifecycle shared by the page and its Node regression tests. */
(function(root) {
  function createSessionTransport(post) {
    let token = null, opening = null, pending = null, closing = null;
    let closed = false, finalView = null;
    return {
      begin(model = "gru") {
        if (opening || token || closing) throw Error('Session already started');
        if (!['gru', 'cnn'].includes(model)) throw Error('Unknown model');
        opening = post('/start', {headers:{'X-Model':model}}).then(data => { token = data.token; return data; });
        return opening;
      },
      frame(time, blob) {
        if (!token || closed || closing) throw Error('Session is finishing');
        if (pending) throw Error('A camera frame is already in flight');
        const request = post('/frame', {headers:{'X-Session':token,'X-Time':String(time)},
          body:blob, signal:AbortSignal.timeout(30000)});
        pending = request;
        return request.finally(() => { if (pending === request) pending = null; });
      },
      finish() {
        if (closed) return Promise.resolve(finalView);
        if (closing) return closing;
        closing = (async () => {
          // A Stop click can occur while /start or /frame is still returning.
          if (opening) { try { await opening; } catch (_) { /* no token was received */ } }
          if (pending) { try { await pending; } catch (_) { /* server lock settles ordering */ } }
          if (token) {
            finalView = await post('/stop', {headers:{'X-Session':token},
              keepalive:true, signal:AbortSignal.timeout(30000)});
          }
          closed = true;
          return finalView;
        })().finally(() => { closing = null; });
        return closing;
      }
    };
  }

  function renderShotList(container, data, document) {
    // Replace the full snapshot. A revised secondary event must not remain as an extra row.
    const rows = data.events.map((event, index) => {
      const row = document.createElement('tr');
      row.dataset.eventId = String(event.id);
      const details = event.reason === 'incomplete_recording_end' ? 'Ending not recorded' :
        event.reason === 'insufficient_track' ? 'Insufficient ball track' :
        event.terminal ? 'Completed on Stop' : 'Model prediction';
      const cells = [String(index+1), event.start_seconds.toFixed(1)+' s', event.predicted,
        details, event.source === 'secondary' ? 'Recovered track' : 'Original track'];
      cells.forEach((text, i) => {
        const cell = document.createElement('td'); cell.textContent = text;
        if (i === 2) cell.className = event.predicted;
        row.appendChild(cell);
      });
      return row;
    });
    container.replaceChildren(...rows);
  }
  const api = {createSessionTransport, renderShotList};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.CourtVisionSession = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
