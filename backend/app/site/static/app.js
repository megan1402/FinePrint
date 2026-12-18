// Client-side search (home) and filters (company page). The pages work without
// this script; it only hides rows.
(function () {
  "use strict";

  function bySelector(selector) {
    return Array.prototype.slice.call(document.querySelectorAll(selector));
  }

  // Company directory: featured grid plus collapsible sectors. Searching
  // hides the featured grid and opens the sectors with a match.
  var search = document.getElementById("company-search");
  if (search) {
    var featured = document.getElementById("featured");
    var groups = bySelector("[data-sector-group]");
    var none = document.getElementById("no-companies");
    search.addEventListener("input", function () {
      var query = search.value.trim().toLowerCase();
      var total = 0;
      featured.hidden = !!query;
      groups.forEach(function (group) {
        var shown = 0;
        Array.prototype.forEach.call(group.querySelectorAll("[data-company]"), function (card) {
          var match = !query || card.getAttribute("data-company").indexOf(query) !== -1;
          card.hidden = !match;
          if (match) shown += 1;
        });
        group.hidden = shown === 0;
        group.open = !!query && shown > 0;
        total += shown;
      });
      none.hidden = total !== 0;
    });
  }

  // Home page feed: filter by company, type and sector.
  var feed = document.getElementById("feed");
  if (feed) {
    var feedRows = bySelector("#feed tbody tr");
    var feedSearch = document.getElementById("feed-search");
    var feedType = document.getElementById("feed-type");
    var feedSector = document.getElementById("feed-sector");
    var feedCount = document.getElementById("feed-count");
    var noFeed = document.getElementById("no-feed");
    var applyFeed = function () {
      var query = feedSearch.value.trim().toLowerCase();
      var shown = 0;
      feedRows.forEach(function (row) {
        var ok =
          (!query || row.getAttribute("data-company").indexOf(query) !== -1) &&
          (!feedType.value || row.getAttribute("data-type") === feedType.value) &&
          (!feedSector.value || row.getAttribute("data-sector") === feedSector.value);
        row.hidden = !ok;
        if (ok) shown += 1;
      });
      feedCount.textContent = shown + (shown === 1 ? " event" : " events");
      noFeed.hidden = shown !== 0;
    };
    [feedSearch, feedType, feedSector].forEach(function (el) {
      el.addEventListener("input", applyFeed);
      el.addEventListener("change", applyFeed);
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
