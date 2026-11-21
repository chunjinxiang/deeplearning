/* Transport lifecycle shared by the page and its Node regression tests. */
(function(root) {
  function createSessionTransport(post) {
    let token = null, opening = null, pending = null, closing = null;
    let closed = false, finalView = null, startVerified = false;
    return {
      begin(model = "gru", options = {}) {
        if (opening || token || closing) throw Error('Session already started');
        if (!['gru', 'cnn'].includes(model)) throw Error('Unknown model');
        const requestedRoom=options.form?.room_recovery;
        if(options.form && typeof requestedRoom!=='boolean')
          throw Error('Room recovery was not included in the session settings. Reload the updated dashboard before starting.');
        opening = post('/start', {headers:{'X-Model':model,...(options.pose ? {'X-Pose':'on'} : {}),...(options.form ? {'Content-Type':'application/json','X-Room-Recovery':requestedRoom?'on':'off'} : {})},...(options.form ? {body:JSON.stringify(options.form)} : {})}).then(data => {
          token = data.token;
          if(typeof requestedRoom==='boolean' && data.room_recovery!==requestedRoom)
            throw Error('The server did not confirm the selected room mode. No frames were sent. Restart the updated app and reload this page.');
          startVerified=true;return data;
        });
        return opening;
      },
      frame(time, blob) {
        if (!token || !startVerified || closed || closing) throw Error('Session is finishing or its mode is unconfirmed');
        if (pending) throw Error('A camera frame is already in flight');
        const request = post('/frame', {headers:{'X-Session':token,'X-Time':String(time)},
          body:blob, signal:AbortSignal.timeout(30000)});
        pending = request;
        return request.finally(() => { if (pending === request) pending = null; });
      },
      async waitForFrame() { if(pending) { try { await pending; } catch (_) {} } },
      async selectShooter(frame, person) {
        if(pending) await pending;
        if(!token || closed || closing) throw Error('Session is finishing');
        return post('/shooter',{headers:{'X-Session':token,'X-Pose-Frame':String(frame),
          'X-Person':person===null?'clear':String(person)}});
      },
      async selectRegions(body) {
        if(pending)await pending;
        if(!token || closed || closing)throw Error('Session is finishing');
        const request=post('/regions',{headers:{'X-Session':token,'Content-Type':'application/json'},body:JSON.stringify(body)});
        pending=request;
        try{return await request;}finally{if(pending===request)pending=null;}
      },
      async calibrateCourt(body) {
        if(pending)await pending;
        if(!token || closed || closing)throw Error('Session is finishing');
        return post('/court',{headers:{'X-Session':token,'Content-Type':'application/json'},body:JSON.stringify(body)});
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
        event.reason === 'basket_interaction_not_observed' ? 'Ball lost at basket' :
        event.reason === 'insufficient_ending_context' ? 'Ending context unavailable' :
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
