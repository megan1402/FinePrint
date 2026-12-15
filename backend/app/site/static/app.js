// Client-side search (home) and filters (company page). The pages work without
// this script; it only hides rows.
(function () {
  "use strict";

  function bySelector(selector) {
    return Array.prototype.slice.call(document.querySelectorAll(selector));
  }

  var search = document.getElementById("company-search");
  if (search) {
    var cards = bySelector("[data-company]");
    var none = document.getElementById("no-companies");
    search.addEventListener("input", function () {
      var query = search.value.trim().toLowerCase();
      var shown = 0;
      cards.forEach(function (card) {
        var match = !query || card.getAttribute("data-company").indexOf(query) !== -1;
        card.hidden = !match;
        if (match) shown += 1;
      });
      if (none) none.hidden = shown !== 0;
    });
  }

  var table = document.getElementById("events");
  if (table) {
    var rows = bySelector("#events tbody tr[data-type]");
    var type = document.getElementById("filter-type");
    var from = document.getElementById("filter-from");
    var to = document.getElementById("filter-to");
    var repeats = document.getElementById("filter-repeats");
    var count = document.getElementById("event-count");
    var empty = document.getElementById("no-events");
    var apply = function () {
      var shown = 0;
      rows.forEach(function (row) {
        var date = row.getAttribute("data-date");
        var ok =
          (!type.value || row.getAttribute("data-type") === type.value) &&
          (!from.value || date >= from.value) &&
          (!to.value || date <= to.value) &&
          (repeats.checked || row.getAttribute("data-repeat") !== "1");
        row.hidden = !ok;
        if (ok) shown += 1;
      });
      if (count) count.textContent = shown + (shown === 1 ? " event" : " events");
      if (empty) empty.hidden = shown !== 0;
    };
    [type, from, to, repeats].forEach(function (el) {
      el.addEventListener("input", apply);
      el.addEventListener("change", apply);
    });
    apply();
  }
})();
