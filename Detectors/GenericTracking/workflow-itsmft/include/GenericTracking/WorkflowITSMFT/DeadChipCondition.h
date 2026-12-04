// Copyright 2019-2026 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file DeadChipCondition.h
/// \brief The ITS's and the MFT's dead chips per timeframe: the detector's
///        time-dependent dead map (`<DET>/Calib/TimeDeadMap`) as a condition
///        input of their `Conditions` (ConditionsITSMFT.h).
///
/// The map holds, per orbit key, the chips dead from that orbit on, and,
/// from version 4, a static part. The list is `TimeDeadMap::getDeadChipsAt`'s,
/// the chips `TimeDeadMap::decodeMap(orbit, ...)` masks for O2's digitizer
/// and reconstruction, so that the tracking skips what they masked: a
/// timeframe takes the entry of the highest key at or below its first orbit,
/// or the first entry when every key is above it, dropped further than the
/// allowed gap, with the static part; a map without time-dependent entries
/// holds nothing dead, its static part included. Here, besides:
///  - a default object holds nothing dead, as O2's digitizer skips it;
///  - another version than 3 or 4 is fatal (O2 logs an error and masks
///    nothing).
/// The list is decoded again only when the entry a timeframe takes changes,
/// which is rarely within a run.
///
/// In MC, O2's ITS/MFT digitizer reads the same object at the same orbit
/// (ITSMFTDigitizerSpec.cxx) and simulates no hits on those chips: the
/// tracking skips what the simulation left out. It also applies the static
/// `<DET>/Calib/DeadMap`, which is not read here.
///
/// The chips are O2's chip IDs, which are the layout's `SensorID`s
/// (`alice::placeAlpides`): what the tracking reads needs no translation.

#ifndef GTRK_WORKFLOWITSMFT_DEADCHIPCONDITION_H_
#define GTRK_WORKFLOWITSMFT_DEADCHIPCONDITION_H_

#include "GenericTracking/Base/Definitions.h"
#include "GenericTracking/Base/LayerSpec.h"
#include "GenericTracking/Workflow/DataSpecs.h"

#include "DataFormatsITSMFT/TimeDeadMap.h"
#include "Framework/CCDBParamSpec.h"
#include "Framework/ConcreteDataMatcher.h"
#include "Framework/InputRecord.h"
#include "Framework/InputSpec.h"
#include "Framework/ProcessingContext.h"

#include <fairlogger/Logger.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <span>
#include <string>
#include <vector>

namespace o2::gtrk::workflow
{

/// The CCDB path of \a Det's time-dependent dead map.
template <DetectorLayout Det>
[[nodiscard]] std::string timeDeadMapPath()
{
  return detectorOrigin<Det>().template as<std::string>() + "/Calib/TimeDeadMap";
}

/// O2's orbit gap for a time-dependent entry: `TimeDeadMap::getDeadChipsAt`'s
/// default, which its digitizer and reconstruction use.
inline constexpr std::int64_t kTimeDeadMapOrbitGap = 330000;

/// The time-dependent entry \a orbit takes among \a keys (sorted), as
/// `TimeDeadMap::getMapAtOrbit` picks it; -1 for none: no entries, or the
/// picked one further than \a orbitGap from \a orbit (a negative gap: no
/// check). Only to tell when the list changes (`DeadChipCondition`).
[[nodiscard]] inline std::int64_t deadMapEntry(std::span<const unsigned long> keys, std::uint32_t orbit, std::int64_t orbitGap)
{
  if (keys.empty()) {
    return -1;
  }
  const auto above = std::ranges::upper_bound(keys, static_cast<unsigned long>(orbit));
  const auto picked = static_cast<std::int64_t>(above == keys.begin() ? *above : *std::prev(above));
  const std::int64_t distance = static_cast<std::int64_t>(orbit) - picked;
  return orbitGap >= 0 && (distance < 0 ? -distance : distance) > orbitGap ? -1 : picked;
}

/// The chips \a map holds dead at \a orbit (`TimeDeadMap::getDeadChipsAt`
/// with its static part), sorted and unique. None for a default object;
/// fatal for another version than 3 or 4.
[[nodiscard]] inline std::vector<SensorID> deadChipsAt(const o2::itsmft::TimeDeadMap& map, std::uint32_t orbit, std::int64_t orbitGap)
{
  std::vector<SensorID> dead;
  if (map.isDefault()) {
    return dead;
  }
  const std::string version = map.getMapVersion();
  if (version != "3" && version != "4") {
    LOGP(fatal, "time dead map version {}: only 3 and 4 are known", version);
    return dead;
  }
  for (const auto chip : map.getDeadChipsAt(orbit, true, static_cast<long>(orbitGap))) {
    dead.push_back(static_cast<SensorID>(chip));
  }
  // The static part and a range may both hold a chip.
  std::ranges::sort(dead);
  dead.erase(std::ranges::unique(dead).begin(), dead.end());
  return dead;
}

/// \a Det's dead map as a condition input, and the sensors dead at an orbit.
template <DetectorLayout Det>
class DeadChipCondition
{
 public:
  /// \a orbitGap: the farthest, in orbits, a timeframe may be from the
  /// time-dependent entry it takes (`kTimeDeadMapOrbitGap`, O2's).
  explicit DeadChipCondition(std::int64_t orbitGap = kTimeDeadMapOrbitGap) : mOrbitGap(orbitGap) {}

  /// Declares the input.
  static void declare(std::vector<o2::framework::InputSpec>& inputs) { inputs.emplace_back(inputBinding<Det>(kBinding), detectorOrigin<Det>(), "TIMEDEADMAP", 0, o2::framework::Lifetime::Condition, o2::framework::ccdbParamSpec(timeDeadMapPath<Det>())); }

  /// At the top of the device's run: delivers a new one through finaliseCCDB.
  static void checkUpdates(o2::framework::ProcessingContext& pc) { pc.inputs().get<o2::itsmft::TimeDeadMap*>(inputBinding<Det>(kBinding).c_str()); }

  /// Whether \a matcher is the dead map, which is then taken.
  bool finaliseCCDB(o2::framework::ConcreteDataMatcher& matcher, void* obj)
  {
    if (!(matcher == o2::framework::ConcreteDataMatcher(detectorOrigin<Det>(), "TIMEDEADMAP", 0))) {
      return false;
    }
    mMap = static_cast<const o2::itsmft::TimeDeadMap*>(obj);
    mKeys = mMap->getEvolvingMapKeys(); // a std::map's keys: sorted
    mDecoded = false;                   // a new object: decoded again on the next call
    LOGP(info, "{}'s time dead map from the CCDB ({}): version {}, {} time-dependent entries{}", Det::name, timeDeadMapPath<Det>(), mMap->getMapVersion(), mKeys.size(), mMap->isDefault() ? ", a default object" : "");
    return true;
  }

  /// The sensors dead at \a orbit (`deadChipsAt`). Empty before the map
  /// arrives. Valid until the next call.
  [[nodiscard]] std::span<const SensorID> deadSensors(std::uint32_t orbit)
  {
    if (mMap == nullptr) {
      return {};
    }
    const std::int64_t entry = deadMapEntry(mKeys, orbit, mOrbitGap);
    if (mDecoded && mDecodedEntry == entry) {
      return mDead; // almost every timeframe
    }
    mDead = deadChipsAt(*mMap, orbit, mOrbitGap);
    mDecoded = true;
    mDecodedEntry = entry;
    LOGP(info, "{}: {} dead chips from orbit {} on (the static part included, entry {})", Det::name, mDead.size(), orbit, entry < 0 ? std::string{"none within the gap"} : std::to_string(entry));
    return mDead;
  }

 private:
  static constexpr const char* kBinding = "gtrkTimeDeadMap";

  std::int64_t mOrbitGap = kTimeDeadMapOrbitGap;
  const o2::itsmft::TimeDeadMap* mMap = nullptr; ///< the CCDB cache's
  std::vector<unsigned long> mKeys;              ///< the time-dependent entries' orbits, sorted (O2's type)
  std::vector<SensorID> mDead;                   ///< the last decoded list, sorted
  bool mDecoded = false;                         ///< whether mDead is decoded for this map
  std::int64_t mDecodedEntry = -1;               ///< the entry mDead was decoded for
};

} // namespace o2::gtrk::workflow

#endif // GTRK_WORKFLOWITSMFT_DEADCHIPCONDITION_H_
