// Copyright 2019-2020 CERN and copyright holders of ALICE O2.
// See https://alice-o2.web.cern.ch/copyright for details of the copyright holders.
// All rights not expressly granted are reserved.
//
// This software is distributed under the terms of the GNU General Public
// License v3 (GPL Version 3), copied verbatim in the file "COPYING".
//
// In applying this license CERN does not waive the privileges and immunities
// granted to it by virtue of its status as an Intergovernmental Organization
// or submit itself to any jurisdiction.

/// \file testFollow.cxx
/// \brief The follow: prediction, proposal and
///        resolution of clusters beyond a track, the outward follow
///        and the sensors by place its hole
///        test reads.

#define BOOST_TEST_DYN_LINK
#define BOOST_TEST_MODULE Test GTRK Follow
#include "GenericTracking/Base/ElementaryMath.h"
#include "GenericTracking/Base/Geometry.h"
#include "GenericTracking/Base/LayerLinks.h"
#include "GenericTracking/Tracking/CpuBackend.h"
#include "GenericTracking/Tracking/Follow.h"
#include "GenericTracking/Tracking/Iteration.h"
#include "GenericTracking/Tracking/SensorCells.h"
#include "GenericTracking/Tracking/SlicePlan.h"

#include "BandMaterial.h"
#include "FollowFixture.h"
#include "SerialReferences.h"
#include "ToyBarrel4Disc8.h"
#include "ToyBarrel8Fixture.h"
#include "UniformMaterial.h"

#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace o2::gtrk
{

namespace
{
using toybarrel8::fittedRows;
using toybarrel8::HeldOccupancy;
using toybarrel8::toyCells;

template <DetectorLayout Det>
IterationParameters<Det> parameters()
{
  auto settings = toybarrel8::iterationSettings();
  return iterationParameters<Det>(settings, VertexConstraint{}, noMaterial<Det>());
}

Scalar phiDifference(Scalar a, Scalar b) { return o2::gpu::CAMath::Abs(o2::math_utils::detail::toPMPi<Scalar>(a - b)); }

constexpr std::uint32_t kMaxClusters = maxChainLayers<toybarrel8::Det>;
using ToyTracks = toybarrel8::FollowTracks<toybarrel8::Det>;
using ToyProposal = FollowProposal<kMaxClusters>;

ToyTracks fittedTrack(const toybarrel8::Fixture& fixture, std::uint32_t firstLayer, std::uint32_t lastLayer, const std::shared_ptr<BoundedMemoryResource>& pool)
{
  std::vector<std::uint32_t> rows;
  for (std::uint32_t layer = firstLayer; layer <= lastLayer; ++layer) {
    rows.push_back(fixture.row(layer));
  }
  return fittedRows(fixture, rows, pool);
}

std::array<std::uint32_t, toybarrel8::kLayers> widthBounds(const toybarrel8::Fixture& fixture) { return frameBounds(*fixture.frame).widthPS; }

/// An iteration that follows, \a holes allowed, the beam constraint with
/// \a beamLine.
IterationParameters<toybarrel8::Det> followParameters(std::int32_t holes = 0, bool beamLine = false)
{
  auto settings = toybarrel8::iterationSettings();
  settings.follow = true;
  settings.followHoles = holes;
  settings.beamConstraint = beamLine;
  return iterationParameters<toybarrel8::Det>(settings, VertexConstraint{}, noMaterial<toybarrel8::Det>());
}

/// Track \a track of \a tracks followed (`FollowStage`), inward too with \a inward; serially, or on \a threads in chunks of
/// \a chunkSize. \a dead, where given, the dead-sensor mask
/// (`SensorCellsView::dead`); else every sensor live.
template <bool BeamLine = false>
ToyProposal followTrack(const toybarrel8::Fixture& fixture, const ToyTracks& tracks, const std::vector<std::uint8_t>& used, const IterationParameters<toybarrel8::Det>& parameters, bool inward = true, std::int32_t threads = 0, std::uint32_t chunkSize = 1U, std::span<const std::uint8_t> dead = {})
{
  auto cells = toyCells().view();
  if (!dead.empty()) {
    BOOST_REQUIRE(dead.size() == static_cast<std::size_t>(toybarrel8::Det::nSensors));
    cells.dead = dead.data();
  }
  const auto widths = widthBounds(fixture);
  std::vector<ToyProposal> proposals(tracks.size());
  const FollowStage<toybarrel8::Det, BeamLine> stage{&parameters, fixture.frame.get(), &toybarrel8::trackingGeometry(), Propagator{}, tracks.view(), used.data(), widths.data(), cells, proposals.data(), inward, 0U};
  if (threads == 0) {
    for (std::uint32_t track = 0; track < tracks.size(); ++track) {
      stage(track);
    }
  } else {
    detail::TaskArena cpuArena{threads};
    CpuStage<TrackletT> cpu{cpuArena};
    cpu.setMemoryPool(std::make_shared<BoundedMemoryResource>());
    cpu.forEachElement(tracks.size(), chunkSize, stage);
  }
  return proposals.front();
}

bool sameProposal(const ToyProposal& a, const ToyProposal& b) { return a.outwardCount == b.outwardCount && a.inwardCount == b.inwardCount && std::ranges::equal(a.outward, b.outward) && std::ranges::equal(a.inward, b.inward); }

/// The follow's passes over \a tracks (`Follow::run`), serially.
StageStatus followAll(const toybarrel8::Fixture& fixture, const IterationParameters<toybarrel8::Det>& parameters, ToyTracks& tracks, std::vector<std::uint8_t>& used, Follow<toybarrel8::Det>& follow)
{
  const HeldOccupancy<toybarrel8::Det> occupancy{*fixture.frame, toybarrel8::trackingGeometry()};
  return follow.run(SerialForEach{}, parameters, *fixture.frame, toybarrel8::trackingGeometry(), Propagator{}, tracks, 0U, true, false, used, widthBounds(fixture), toyCells().view(), occupancy.view());
}

template <DetectorLayout Det>
SensorID crossedSensor(const TrackingGeometry<Det>& geometry, const Propagator& propagator, const BoundTrackState& state, LayerID target, PropagationDirection direction)
{
  const auto& from = geometry.surface(state.surface);
  const SensorID begin = firstSensorOfLayer<Det>(target);
  const SensorID end = firstSensorOfLayer<Det>(static_cast<LayerID>(target + 1U));
  for (SensorID sensor = begin; sensor < end; ++sensor) {
    BoundTrackState probe = state;
    if (propagate(propagator, probe, from, geometry.surface(sensor), direction).status == PropagationStatus::kOk) {
      return sensor;
    }
  }
  return kInvalidSensorID;
}

template <DetectorLayout Det>
void checkAgainstSensor(const TrackingGeometry<Det>& geometry, const IterationParameters<Det>& iteration, const Propagator& propagator, BoundTrackState state, LayerID target, PropagationDirection direction)
{
  const auto source = geometry.surface(state.surface).layer;
  const auto link = direction == PropagationDirection::kForward ? linkOf<Det>(source, target) : linkOf<Det>(target, source);
  BOOST_REQUIRE(link < nLinks<Det>);
  const auto prediction = predictLayerCrossing(propagator, iteration, geometry.surface(state.surface), state, target, direction);
  BOOST_REQUIRE(prediction.status == PropagationStatus::kOk);
  const auto sensor = crossedSensor(geometry, propagator, state, target, direction);
  BOOST_REQUIRE(sensor != kInvalidSensorID);
  const auto propagated = propagate(propagator, state, geometry.surface(state.surface), geometry.surface(sensor), direction);
  BOOST_REQUIRE(propagated.status == PropagationStatus::kOk);
  Scalar global[3]{};
  surfaceToGlobal(geometry.surface(sensor), state.loc0(), state.loc1(), global);
  const auto phi = azimuth(global[0], global[1]);
  const auto second = secondCoordinate<Det>(target, hypotOf(global[0], global[1]), global[2]);
  BOOST_TEST(phiDifference(prediction.phi, phi) <= iteration.windows[link].phiHalfWidth);
  BOOST_TEST(o2::gpu::CAMath::Abs(prediction.second - second) <= iteration.windows[link].secondHalfWidth);
}

/// \a hits with the ones outside layer \a layer turned there by \a angle.
std::vector<toybarrel8::Hit> kinkedBeyond(std::vector<toybarrel8::Hit> hits, LayerID layer, double angle)
{
  const double at = layerDistance<toybarrel8::Det>(layer);
  for (auto& hit : hits) {
    if (hit.point.layer > layer) {
      const double shift = angle * (static_cast<double>(hit.point.r) - at);
      hit.point = toybarrel8::moved(hit.point, 0., shift);
      hit.loc0 += static_cast<Scalar>(shift);
    }
  }
  return hits;
}

/// The first step of a follow from \a state toward \a row, as the walk
/// makes it (`updateCandidate`, nominal): its chi2 and sqrt|V| [cm^2].
std::pair<double, double> firstStep(const toybarrel8::Fixture& fixture, const BoundTrackState& state, std::uint32_t row, PropagationDirection direction, const UniformMaterial& material = UniformMaterial{})
{
  BoundTrackState updated;
  CovarianceFactors factors;
  Scalar chi2 = 0.F;
  Scalar determinant = 0.F;
  BOOST_REQUIRE((follow::updateCandidate<true>(Propagator{}, toybarrel8::trackingGeometry(), material, measurementAt(fixture.frame->measurements(), row), direction, state, factorCovariance(state.cov), updated, factors, chi2, &determinant)));
  return {static_cast<double>(chi2), std::sqrt(static_cast<double>(determinant))};
}

/// Whether a query at \a surface's centre, with no reach, visits it.
template <DetectorLayout Det>
bool visitedAtItsCentre(const SensorCells<Det>& cells, const TrackingSurface& surface)
{
  const bool barrel = Detector<Det>::isBarrelLayer(surface.layer);
  Scalar centre[3]{};
  surfaceToGlobal(surface, 0.F, 0.F, centre);
  const auto phi = o2::math_utils::detail::to02Pi<Scalar>(std::atan2(centre[1], centre[0]));
  const Scalar second = barrel ? centre[2] : std::hypot(centre[0], centre[1]);
  return cells.view().anySensor(surface.layer, phi, 0.F, second, 0.F, [&](std::uint32_t id) { return id == surface.id; });
}

} // namespace

BOOST_AUTO_TEST_CASE(ToyBarrelPredictionMatchesTheHelixAndTheCrossedSensor)
{
  using namespace toybarrel8;
  constexpr double kStartPhi = 0.37;
  constexpr double kSlope = 0.04;
  constexpr double kPt = 1.7;
  const auto hits = sensorHelixHits(kStartPhi, kSlope, kPt);
  BOOST_REQUIRE(hits.size() == kLayers);
  const auto& geometry = trackingGeometry();
  const auto iteration = parameters<Det>();
  const Propagator propagator;
  const auto theta = static_cast<Scalar>(std::atan2(1., kSlope));
  const Scalar sinTheta = std::sin(theta);
  const double curvature = 1. / curvatureRadius(kPt, 20.);
  const double arc = static_cast<double>(hits[0].point.z) / kSlope;

  BoundTrackState state;
  state.par[kLoc0] = hits[0].loc0;
  state.par[kLoc1] = hits[0].loc1;
  state.par[kPhi] = static_cast<Scalar>(kStartPhi + (curvature * arc));
  state.par[kTheta] = theta;
  state.par[kQOverP] = -sinTheta / static_cast<Scalar>(kPt);
  state.surface = hits[0].surface;
  const auto prediction = predictLayerCrossing(propagator, iteration, geometry.surface(state.surface), state, 1, PropagationDirection::kForward);
  BOOST_REQUIRE(prediction.status == PropagationStatus::kOk);
  const auto nominal = helixAt(kStartPhi, kSlope, kPt, 1);
  BOOST_TEST(phiDifference(prediction.phi, nominal.phi) < 2.e-6F);
  BOOST_TEST(o2::gpu::CAMath::Abs(prediction.second - nominal.z) < 2.e-5F);
  checkAgainstSensor(geometry, iteration, propagator, state, 1, PropagationDirection::kForward);
}

BOOST_AUTO_TEST_CASE(BarrelAndDiscPredictionsMatchCrossedSensors)
{
  using Mixed = detectors::ToyBarrel4Disc8;
  const auto detector = toyGeometry<Mixed>();
  // On the heap: its material tables are too large for the stack.
  const auto geometryOwner = std::make_unique<const TrackingGeometry<Mixed>>(detector);
  const TrackingGeometry<Mixed>& geometry = *geometryOwner;
  const auto iteration = parameters<Mixed>();
  const Propagator propagator;

  BoundTrackState barrel;
  barrel.surface = firstSensorOfLayer<Mixed>(0);
  const auto& barrelSurface = geometry.surface(barrel.surface);
  barrel.par[kPhi] = o2::gpu::CAMath::ATan2(barrelSurface.origin[1], barrelSurface.origin[0]);
  barrel.par[kTheta] = 1.4F;
  barrel.par[kQOverP] = 0.2F;
  checkAgainstSensor(geometry, iteration, propagator, barrel, 1, PropagationDirection::kForward);

  constexpr LayerID kDisc = 8;
  constexpr LayerID kNextDisc = 9;
  BoundTrackState disc;
  disc.surface = firstSensorOfLayer<Mixed>(kDisc);
  const auto& discSurface = geometry.surface(disc.surface);
  const Scalar radius = hypotOf(discSurface.origin[0], discSurface.origin[1]);
  disc.par[kPhi] = o2::gpu::CAMath::ATan2(discSurface.origin[1], discSurface.origin[0]);
  disc.par[kTheta] = o2::gpu::CAMath::ATan2(radius, discSurface.origin[2]);
  disc.par[kQOverP] = 0.2F;
  checkAgainstSensor(geometry, iteration, propagator, disc, kNextDisc, PropagationDirection::kForward);
}

/// A track at eta ~ 0 reaches a forward disc only after looping round many
/// times. That crossing is not the next layer of its arc, and its covariance
/// is past what float can factorise, so the prediction refuses it; a track
/// that reaches the same disc within half a turn is predicted.
BOOST_AUTO_TEST_CASE(PredictionRefusesACrossingPastHalfATurn)
{
  using Mixed = detectors::ToyBarrel4Disc8;
  const auto detector = toyGeometry<Mixed>();
  // On the heap: its material tables are too large for the stack.
  const auto geometryOwner = std::make_unique<const TrackingGeometry<Mixed>>(detector);
  const TrackingGeometry<Mixed>& geometry = *geometryOwner;
  const auto iteration = parameters<Mixed>();
  const Propagator propagator;

  constexpr LayerID kBarrel = 0;
  LayerID disc = kInvalidLayerID;
  for (std::uint32_t link = 0; link < nLinks<Mixed> && disc == kInvalidLayerID; ++link) {
    if (Mixed::layerLinks[link].from == kBarrel && !Detector<Mixed>::isBarrelLayer(Mixed::layerLinks[link].to)) {
      disc = Mixed::layerLinks[link].to;
    }
  }
  BOOST_REQUIRE(disc != kInvalidLayerID);
  const auto& discSurface = geometry.surface(firstSensorOfLayer<Mixed>(disc));
  const bool forwardZ = discSurface.origin[2] > 0.F;

  BoundTrackState state;
  state.surface = firstSensorOfLayer<Mixed>(kBarrel);
  const auto& start = geometry.surface(state.surface);
  state.par[kPhi] = o2::gpu::CAMath::ATan2(start.origin[1], start.origin[0]);
  // cot(theta) = 0.0103 and p = 0.5 GeV: a track that loops many times
  // before it reaches the disc.
  constexpr Scalar kNearlyTransverse = 1.5605F;
  state.par[kTheta] = forwardZ ? kNearlyTransverse : kPi<Scalar> - kNearlyTransverse;
  state.par[kQOverP] = 2.F;
  const auto looper = predictLayerCrossing(propagator, iteration, start, state, disc, PropagationDirection::kForward);
  BOOST_TEST((looper.status == PropagationStatus::kTooManyTurns));

  state.par[kTheta] = o2::gpu::CAMath::ATan2(hypotOf(discSurface.origin[0], discSurface.origin[1]), discSurface.origin[2]);
  const auto direct = predictLayerCrossing(propagator, iteration, start, state, disc, PropagationDirection::kForward);
  BOOST_TEST((direct.status == PropagationStatus::kOk));
}

/// A predicted covariance that is not positive definite can give a negative
/// or NaN chi2, or a NaN posterior. The update is refused rather than handed
/// back with a chi2 that can pass the cut, or win it when negative.
BOOST_AUTO_TEST_CASE(UpdateRefusesAnIndefiniteCovariance)
{
  using Mixed = detectors::ToyBarrel4Disc8;
  const auto detector = toyGeometry<Mixed>();
  // On the heap: its material tables are too large for the stack. Its link
  // material a medium's, for the steps that take material.
  const auto geometryOwner = [&] {
    auto made = std::make_unique<TrackingGeometry<Mixed>>(detector);
    fillFromMedium<Mixed>(made->material(), UniformMaterial{.x2X0PerCm = 1.e-3F, .rho = 0.1F});
    return made;
  }();
  const TrackingGeometry<Mixed>& geometry = *geometryOwner;
  const Propagator propagator;
  const detail::LinkSteps material;

  BoundTrackState state;
  state.surface = firstSensorOfLayer<Mixed>(0);
  const auto& start = geometry.surface(state.surface);
  state.par[kPhi] = o2::gpu::CAMath::ATan2(start.origin[1], start.origin[0]);
  state.par[kTheta] = 1.4F;
  state.par[kQOverP] = 0.2F;
  for (std::uint32_t i = 0; i < kNBoundParams; ++i) {
    state.variance(i) = 1.e-4F;
  }
  const auto sensor = crossedSensor(geometry, propagator, state, 1, PropagationDirection::kForward);
  BOOST_REQUIRE(sensor != kInvalidSensorID);
  BoundTrackState atTarget = state;
  BOOST_REQUIRE(propagate(propagator, atTarget, start, geometry.surface(sensor), PropagationDirection::kForward).status == PropagationStatus::kOk);
  const Measurement measurement{
    .loc0 = atTarget.loc0(),
    .loc1 = atTarget.loc1(),
    .timePS = test::toyTimeBox(test::kToyTrackTimeNS).start,
    .widthPS = test::toyTimeBox(test::kToyTrackTimeNS).width,
    .varLoc0 = 1.e-6F,
    .covLoc01 = 0.F,
    .varLoc1 = 1.e-6F,
    .clusterIndex = 0U,
    .surface = sensor,
  };

  BoundTrackState output;
  CovarianceFactors outputFactors;
  Scalar chi2 = 0.F;
  BOOST_REQUIRE(follow::updateCandidate(propagator, geometry, material, measurement, PropagationDirection::kForward, state, factorCovariance(state.cov), output, outputFactors, chi2));
  BOOST_TEST(chi2 >= 0.F);

  // A negative loc0 variance, as a covariance past what float can hold ends
  // up with: its factors are not those of a covariance, and the step refuses
  // them before a negative chi2 could win the comparison.
  state.variance(kLoc0) = -1.e-2F;
  Measurement displaced = measurement;
  displaced.loc0 += 0.01F;
  BOOST_TEST(!follow::updateCandidate(propagator, geometry, material, displaced, PropagationDirection::kForward, state, factorCovariance(state.cov), output, outputFactors, chi2));
}

/// Navigation, both ways: a track on layers 0-4 takes 5-7 outward, one on
/// 3-7 takes 2-0 inward, one on 2-5 both; the same on any threads; a track
/// on every layer is not followed.
BOOST_AUTO_TEST_CASE(AFollowTakesTheRowsBeyondTheTrackBothWays)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  BOOST_REQUIRE(hits.size() == kLayers);
  const Fixture fixture{hits};
  const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto parameters = followParameters();

  const auto outerTracks = fittedTrack(fixture, 0U, 4U, pool);
  const auto outward = followTrack(fixture, outerTracks, used, parameters);
  BOOST_REQUIRE(outward.outwardCount == 3U);
  BOOST_TEST(outward.inwardCount == 0U);
  for (std::uint32_t i = 0; i < 3U; ++i) {
    BOOST_TEST(outward.outward[i] == fixture.row(5U + i));
  }
  const auto innerTracks = fittedTrack(fixture, 3U, 7U, pool);
  const auto inward = followTrack(fixture, innerTracks, used, parameters);
  BOOST_TEST(inward.outwardCount == 0U);
  BOOST_REQUIRE(inward.inwardCount == 3U);
  for (std::uint32_t i = 0; i < 3U; ++i) {
    BOOST_TEST(inward.inward[i] == fixture.row(2U - i));
  }
  const auto middleTracks = fittedTrack(fixture, 2U, 5U, pool);
  const auto both = followTrack(fixture, middleTracks, used, parameters);
  BOOST_REQUIRE(both.outwardCount == 2U);
  BOOST_REQUIRE(both.inwardCount == 2U);
  BOOST_TEST(both.outward[0] == fixture.row(6U));
  BOOST_TEST(both.outward[1] == fixture.row(7U));
  BOOST_TEST(both.inward[0] == fixture.row(1U));
  BOOST_TEST(both.inward[1] == fixture.row(0U));

  for (const std::int32_t threads : {1, 2, 4}) {
    for (const std::uint32_t chunk : {1U, 2U, 7U}) {
      BOOST_TEST(sameProposal(followTrack(fixture, middleTracks, used, parameters, true, threads, chunk), both));
    }
  }
  const auto whole = fittedTrack(fixture, 0U, kLayers - 1U, pool);
  const auto none = followTrack(fixture, whole, used, parameters);
  BOOST_TEST(none.outwardCount + none.inwardCount == 0U);
}

/// Inward stays off where the iteration shares innermost rows.
BOOST_AUTO_TEST_CASE(InwardStaysOffWithSharedInnermostRows)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 2U, 5U, pool);
  const auto proposal = followTrack(fixture, tracks, used, followParameters(), false);
  BOOST_TEST(proposal.outwardCount == 2U);
  BOOST_TEST(proposal.inwardCount == 0U);
}

/// Inward from the beam line's update: the
/// same rows on a track from the origin.
BOOST_AUTO_TEST_CASE(InwardFromTheBeamLineTakesTheSameRows)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(1.1, -0.02, 2.2);
  const Fixture fixture{hits};
  const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 3U, 7U, pool);
  const auto plain = followTrack(fixture, tracks, used, followParameters());
  const auto beam = followTrack<true>(fixture, tracks, used, followParameters(0, true));
  BOOST_REQUIRE(plain.inwardCount == 3U);
  BOOST_TEST(sameProposal(beam, plain));
}

BOOST_AUTO_TEST_CASE(AFollowRejectsUsedNoiseAndDisplacedRows)
{
  using namespace toybarrel8;
  const auto clean = sensorHelixHits(1.1, -0.02, 2.2);
  BOOST_REQUIRE(clean.size() == kLayers);
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto parameters = followParameters();

  // Row 5 taken: a hole on layer 5 ends the follow.
  const Fixture fixture{clean};
  const auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  used[fixture.row(5U)] = kExclusive;
  BOOST_TEST(followTrack(fixture, tracks, used, parameters).outwardCount == 0U);

  auto withNoise = clean;
  Hit noise = clean[5];
  noise.point = moved(noise.point, 0.02, 0.02);
  noise.loc0 += 0.02F;
  noise.loc1 += 0.02F;
  withNoise.push_back(noise);
  const Fixture noiseFixture{withNoise};
  const auto noiseTracks = fittedTrack(noiseFixture, 0U, 4U, pool);
  const std::vector<std::uint8_t> noiseUsed(noiseFixture.frame->size(), kFree);
  const auto noiseProposal = followTrack(noiseFixture, noiseTracks, noiseUsed, parameters);
  BOOST_REQUIRE(noiseProposal.outwardCount == 3U);
  BOOST_TEST(noiseProposal.outward[0] == noiseFixture.row(5U));

  // Row 5 displaced: no row on layer 5 within the gate, a hole.
  auto displaced = clean;
  displaced[5].point = moved(displaced[5].point, 0.02, 0.02);
  displaced[5].loc0 += 0.02F;
  displaced[5].loc1 += 0.02F;
  const Fixture displacedFixture{displaced};
  const auto displacedTracks = fittedTrack(displacedFixture, 0U, 4U, pool);
  const std::vector<std::uint8_t> displacedUsed(displacedFixture.frame->size(), kFree);
  BOOST_TEST(followTrack(displacedFixture, displacedTracks, displacedUsed, parameters).outwardCount == 0U);
}

BOOST_AUTO_TEST_CASE(AFollowSkipsATrackWithoutFittedEndStates)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(1.1, -0.02, 2.2);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  auto tracks = fittedTrack(fixture, 2U, 5U, pool);
  tracks.view().status[0] = PropagationStatus::kNoIntersection;
  tracks.view().state[0].surface = kInvalidSensorID;
  tracks.view().outwardState[0].surface = kInvalidSensorID;
  const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  const auto proposal = followTrack(fixture, tracks, used, followParameters());
  BOOST_TEST(proposal.outwardCount == 0U);
  BOOST_TEST(proposal.inwardCount == 0U);
}

/// A hole: a layer whose sensor the track crosses without a free row. Past
/// the budget the direction ends; within it, it goes on -- in the toy no
/// link leads past a layer, so it ends there all the same, its holes spent.
BOOST_AUTO_TEST_CASE(AHoleEndsTheDirectionPastItsBudget)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(1.1, -0.02, 2.2);
  const Fixture fixture{hits};
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  used[fixture.row(5U)] = kExclusive;
  used[fixture.row(1U)] = kExclusive;
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 2U, 4U, pool);
  for (const std::int32_t holes : {0, 1}) {
    const auto proposal = followTrack(fixture, tracks, used, followParameters(holes));
    BOOST_TEST(proposal.outwardCount == 0U);
    BOOST_TEST(proposal.inwardCount == 0U);
  }
}

/// A dead layer: layer 5's row taken, a track on layers 0-4 crosses layer
/// 5's sensor without a row. Live, that is a hole and the direction ends
/// there. With layer 5's sensors dead it is a step without a measurement:
/// no hole, the walk is carried onto the dead sensor, goes on over its
/// links and takes rows 6 and 7. In the barrel, without material, a gap's
/// targets from layer 4's state would reach them all the same: what the
/// step adds there is its material; on discs, whose skips have no link, it
/// is the only way past.
BOOST_AUTO_TEST_CASE(ADeadLayerIsNoHoleAndTheRowsBeyondItAreTaken)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  used[fixture.row(5U)] = kExclusive;
  BOOST_TEST(followTrack(fixture, tracks, used, followParameters(), false).outwardCount == 0U);

  std::vector<std::uint8_t> dead(static_cast<std::size_t>(Det::nSensors), 0U);
  for (SensorID sensor = firstSensorOfLayer<Det>(5U); sensor < firstSensorOfLayer<Det>(6U); ++sensor) {
    dead[sensor] = 1U;
  }
  const auto proposal = followTrack(fixture, tracks, used, followParameters(), false, 0, 1U, dead);
  BOOST_TEST(proposal.outwardCount == 2U);
  BOOST_TEST(proposal.outward[0] == fixture.row(6U));
  BOOST_TEST(proposal.outward[1] == fixture.row(7U));
}

namespace
{
/// The mixed toy (`detectors::ToyBarrel4Disc8`) for a follow over its discs:
/// its sensors with the link material without any (`noMaterial`), a helix's
/// hits on its sensors, one timeframe of them and a track on some.
namespace mixedtoy
{
using Det = detectors::ToyBarrel4Disc8;
constexpr std::uint32_t kMaxClusters = maxChainLayers<Det>;
using Tracks = BoundedColumns<TrackOf<kMaxClusters>::template RecordT>;
using Proposal = FollowProposal<kMaxClusters>;

const TrackingGeometry<Det>& trackingGeometry()
{
  static const auto detector = toyGeometry<Det>();
  // On the heap: its material tables are too large for the stack.
  static const auto tracking = [] {
    auto made = std::make_unique<TrackingGeometry<Det>>(detector);
    made->material() = noMaterial<Det>();
    return made;
  }();
  return *tracking;
}

const SensorCells<Det>& cells()
{
  static const SensorCells<Det> sensorCells(trackingGeometry());
  return sensorCells;
}

struct Hit {
  test::FramePoint point;
  SensorID surface = kInvalidSensorID;
  Scalar loc0 = 0.F;
  Scalar loc1 = 0.F;
};

/// A helix from the origin at 2 T on each of \a layers, in their order: the
/// first sensor whose plane it meets inside its bounds (as
/// `toybarrel8::sensorHelixHits`), near the layer's radius on the barrel
/// and its z on a disc.
std::vector<Hit> helixHits(double phi0, double slope, double ptGeV, std::initializer_list<LayerID> layers)
{
  const auto& tracking = trackingGeometry();
  const double curvature = 1. / curvatureRadius(ptGeV, 20.);
  const auto at = [&](double arc, double position[3]) {
    const double direction = phi0 + (curvature * arc);
    position[0] = (std::sin(direction) - std::sin(phi0)) / curvature;
    position[1] = (std::cos(phi0) - std::cos(direction)) / curvature;
    position[2] = slope * arc;
  };
  std::vector<Hit> hits;
  for (const LayerID layer : layers) {
    const double crossing = Detector<Det>::isBarrelLayer(layer) ? 2. * std::asin(0.5 * curvature * layerDistance<Det>(layer)) / curvature : discZ<Det>(layer) / slope;
    const auto before = hits.size();
    const SensorID end = firstSensorOfLayer<Det>(static_cast<LayerID>(layer + 1U));
    for (SensorID sensor = firstSensorOfLayer<Det>(layer); sensor < end && hits.size() == before; ++sensor) {
      const auto& surface = tracking.surface(sensor);
      const auto height = [&](double arc) {
        double position[3]{};
        at(arc, position);
        double local[3];
        surfaceToLocal(surface, position, local);
        return local[2];
      };
      double low = 0.8 * crossing;
      double high = 1.3 * crossing;
      if ((height(low) < 0.) == (height(high) < 0.)) {
        continue;
      }
      for (std::int32_t i = 0; i < 100; ++i) {
        const double middle = 0.5 * (low + high);
        ((height(middle) < 0.) == (height(low) < 0.) ? low : high) = middle;
      }
      double position[3]{};
      at(0.5 * (low + high), position);
      const Scalar global[3]{static_cast<Scalar>(position[0]), static_cast<Scalar>(position[1]), static_cast<Scalar>(position[2])};
      Scalar local[3]{};
      surfaceToLocal(surface, global, local);
      if (!surface.bounds.isInside(local[0], local[1])) {
        continue;
      }
      hits.push_back({
        .point =
          {
            .layer = layer,
            .x = global[0],
            .y = global[1],
            .z = global[2],
            .r = static_cast<Scalar>(std::hypot(position[0], position[1])),
            .phi = static_cast<Scalar>(to02PiOf(std::atan2(position[1], position[0]))),
          },
        .surface = sensor,
        .loc0 = local[0],
        .loc1 = local[1],
      });
    }
    BOOST_REQUIRE_MESSAGE(hits.size() == before + 1U, "the helix meets no sensor of layer " << static_cast<std::int32_t>(layer));
  }
  return hits;
}

/// One timeframe of \a hits, a measurement each, at one time: its cluster
/// index its hit's.
struct Fixture {
  explicit Fixture(const std::vector<Hit>& hits)
    : geometry(test::cappedGrid<Det>(20., test::toyGridParameters(), test::toyWindows(), VertexConstraint{.z = 0., .sigmaZ = 0.02, .sigmaTransverse = 0.001}, 16, 8)),
      offsets(static_cast<std::size_t>(geometry.bucketCount()) + 1U),
      frame(test::frameOf(
        geometry, static_cast<std::uint32_t>(hits.size()), [&](std::size_t i) { return hits[i].point; }, [](std::size_t /*i*/) { return test::toyTimeBox(test::kToyTrackTimeNS); },
        [](std::size_t /*i*/) { return test::PointVariances{.z = 2.e-6F, .r = 2.e-6F, .rPhi = 2.e-6F}; }, columns, offsets,
        [&](std::size_t i, std::uint32_t row) {
          columns.surface[row] = hits[i].surface;
          columns.loc0[row] = hits[i].loc0;
          columns.loc1[row] = hits[i].loc1;
          columns.varLoc0[row] = 2.e-6F;
          columns.varLoc1[row] = 2.e-6F;
        }))
  {
  }

  /// The row of hit \a logical.
  [[nodiscard]] std::uint32_t row(std::size_t logical) const { return static_cast<std::uint32_t>(std::ranges::find(columns.clusterIndex, static_cast<std::uint32_t>(logical)) - columns.clusterIndex.begin()); }

  GridGeometry<Det> geometry;
  std::vector<std::uint32_t> offsets;
  MeasurementStore columns;
  std::unique_ptr<TimeFrame<Det>> frame;
};

/// The fit of \a fixture's hits \a logical, in their order, into \a rows.
auto fitOf(const Fixture& fixture, std::initializer_list<std::size_t> logical, ClusterList<kMaxClusters>& rows)
{
  std::ranges::fill(rows.index, ClusterList<kMaxClusters>::kNoCluster);
  std::uint32_t count = 0U;
  for (const auto hit : logical) {
    rows.index[count++] = fixture.row(hit);
  }
  return fitMeasurements(Propagator{}, trackingGeometry(), UniformMaterial{}, RowChain<Det>{.frame = fixture.frame.get(), .rows = rows.index}, static_cast<std::int32_t>(count));
}

/// The track of \a fixture's hits \a logical, innermost first, fitted.
Tracks fittedTrack(const Fixture& fixture, std::initializer_list<std::size_t> logical, const std::shared_ptr<BoundedMemoryResource>& pool)
{
  ClusterList<kMaxClusters> rows;
  const auto fit = fitOf(fixture, logical, rows);
  BOOST_REQUIRE(fit.status == PropagationStatus::kOk);
  Tracks tracks;
  tracks.setMemoryResource(pool.get());
  tracks.resize(1U);
  auto view = tracks.view();
  view.state[0] = fit.state;
  view.outwardState[0] = fit.outwardState;
  view.chi2[0] = fit.chi2;
  view.ndf[0] = fit.ndf;
  view.status[0] = fit.status;
  view.clusters[0] = rows;
  view.count[0] = static_cast<std::uint8_t>(logical.size());
  view.iteration[0] = 0U;
  view.addedOutward[0] = 0U;
  view.addedInward[0] = 0U;
  return tracks;
}
} // namespace mixedtoy
} // namespace

/// A dead disc takes no step: a track on barrel layer 0 and discs 8 and 9
/// crosses disc 10, whose sensors are dead, and has a row on disc 11.
/// 9 -> 11 is no link and the composed step is the barrel's only, so the
/// refit of the rows a step onto disc 10 would give -- on to row 11 over
/// disc 10's links -- fails (`kNoMaterial`). The dead disc is passed as a
/// gap: disc 11, beyond it, is no link from disc 9 and makes no window. The
/// walk searches what the walk with disc 10 live, a hole there and one hole
/// allowed, does -- the same targets -- and takes no row.
BOOST_AUTO_TEST_CASE(ADeadDiscTakesNoStepAndNoRowPastIt)
{
  using Mixed = mixedtoy::Det;
  constexpr LayerID kDead = 10U;
  static_assert(!Detector<Mixed>::isBarrelLayer(kDead));
  static_assert(linkOf<Mixed>(9U, 11U) == kNoLink && linkOf<Mixed>(11U, 9U) == kNoLink);
  static_assert(linkOf<Mixed>(9U, kDead) != kNoLink && linkOf<Mixed>(kDead, 11U) != kNoLink);
  struct Seen {
    std::vector<std::pair<LayerID, Crossing>> holes;
    std::vector<LayerID> targets;
    std::uint32_t deadSteps = 0U;
  };
  struct Observer : follow::NoObserver {
    Seen* seen = nullptr;
    mutable bool outward = false;
    void begin(PropagationDirection direction) const { outward = direction == PropagationDirection::kForward; }
    void target(LayerID layer, const CandidateWindow& /*window*/) const
    {
      if (outward) {
        seen->targets.push_back(layer);
      }
    }
    void hole(LayerID layer, Crossing crossing) const
    {
      if (outward) {
        seen->holes.emplace_back(layer, crossing);
      }
    }
    void deadStep(LayerID /*layer*/, SensorID /*sensor*/, const BoundParameters& /*state*/, const CovarianceFactors& /*factors*/) const { seen->deadSteps += outward ? 1U : 0U; }
  };
  // Hits 0-3: layer 0 and discs 8, 9 and 11.
  const auto hits = mixedtoy::helixHits(0.6, 2.2, 1.8, {0U, 8U, 9U, 11U});
  const mixedtoy::Fixture fixture{hits};
  ClusterList<mixedtoy::kMaxClusters> pastTheDisc;
  BOOST_TEST((mixedtoy::fitOf(fixture, {0U, 1U, 2U, 3U}, pastTheDisc).status == PropagationStatus::kNoMaterial));

  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = mixedtoy::fittedTrack(fixture, {0U, 1U, 2U}, pool);
  const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  const auto widths = frameBounds(*fixture.frame).widthPS;
  const auto view = tracks.view();
  const auto observe = [&](const std::vector<std::uint8_t>& dead, std::int32_t holes) {
    auto settings = test::toyIteration(test::toyWindows());
    settings.follow = true;
    settings.followHoles = holes;
    const auto parameters = iterationParameters<Mixed>(settings, VertexConstraint{}, noMaterial<Mixed>());
    auto sensorCells = mixedtoy::cells().view();
    sensorCells.dead = dead.data();
    std::vector<mixedtoy::Proposal> proposals(1U);
    const FollowStage<Mixed> stage{&parameters, fixture.frame.get(), &mixedtoy::trackingGeometry(), Propagator{}, view, used.data(), widths.data(), sensorCells, proposals.data(), false, 0U};
    Seen seen;
    stage.follow(view.state[0], view.outwardState[0], view.clusters[0], view.count[0], proposals[0], Observer{{}, &seen});
    return std::pair{seen, proposals[0]};
  };

  std::vector<std::uint8_t> dead(static_cast<std::size_t>(Mixed::nSensors), 0U);
  const auto [live, liveProposal] = observe(dead, 1);
  for (SensorID sensor = firstSensorOfLayer<Mixed>(kDead); sensor < firstSensorOfLayer<Mixed>(static_cast<LayerID>(kDead + 1U)); ++sensor) {
    dead[sensor] = 1U;
  }
  const auto [past, pastProposal] = observe(dead, 0);

  BOOST_REQUIRE(!live.holes.empty());
  BOOST_TEST(live.holes[0].first == kDead);
  BOOST_TEST((live.holes[0].second == Crossing::kLive));
  BOOST_REQUIRE(!past.holes.empty());
  BOOST_TEST(past.holes[0].first == kDead);
  BOOST_TEST((past.holes[0].second == Crossing::kDead));
  BOOST_TEST(past.deadSteps == 0U);
  BOOST_TEST(past.targets == live.targets, boost::test_tools::per_element());
  BOOST_TEST((std::ranges::find(past.targets, LayerID{11U}) == past.targets.end()));
  BOOST_TEST(pastProposal.outwardCount == 0U);
  BOOST_TEST(pastProposal.outwardCount == liveProposal.outwardCount);
  BOOST_TEST(pastProposal.inwardCount == liveProposal.inwardCount);
}

/// A dead layer with no row past it: a track on layers 0-4, rows 5, 6 and
/// 7 taken and layer 5's sensors dead. The walk steps onto layer 5's dead
/// sensor, crosses layer 6's without a row -- a hole past the budget -- and
/// is put back where it came from: the direction takes no row.
BOOST_AUTO_TEST_CASE(ADeadLayerWithNothingPastItTakesNoRow)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  for (const std::uint32_t layer : {5U, 6U, 7U}) {
    used[fixture.row(layer)] = kExclusive;
  }
  std::vector<std::uint8_t> dead(static_cast<std::size_t>(Det::nSensors), 0U);
  for (SensorID sensor = firstSensorOfLayer<Det>(5U); sensor < firstSensorOfLayer<Det>(6U); ++sensor) {
    dead[sensor] = 1U;
  }
  const auto proposal = followTrack(fixture, tracks, used, followParameters(), false, 0, 1U, dead);
  BOOST_TEST(proposal.outwardCount == 0U);
}

/// What an observer sees of the dead layer's step, the track and rows of
/// `ADeadLayerIsNoHoleAndTheRowsBeyondItAreTaken`: outward, layer 5's test
/// is `Crossing::kDead`, then the step onto one of its sensors, from whose
/// state on layer 5 the search goes on and finds layer 6 -- the target
/// after the step, never one before it. Live, the same test is
/// `Crossing::kLive` and there is no such step.
BOOST_AUTO_TEST_CASE(AnObserverSeesTheDeadStepAndTheStateItGoesOnFrom)
{
  using namespace toybarrel8;
  struct Seen {
    std::vector<std::pair<LayerID, Crossing>> holes;
    std::vector<LayerID> targets;
    std::vector<SensorID> deadSensors;
    std::vector<LayerID> deadLayers;
    std::vector<LayerID> deadStateLayers;
    std::vector<std::size_t> targetsBeforeDead;
  };
  struct Observer : follow::NoObserver {
    Seen* seen = nullptr;
    mutable bool outward = false;
    void begin(PropagationDirection direction) const { outward = direction == PropagationDirection::kForward; }
    void target(LayerID layer, const CandidateWindow& /*window*/) const
    {
      if (outward) {
        seen->targets.push_back(layer);
      }
    }
    void hole(LayerID layer, Crossing crossing) const
    {
      if (outward) {
        seen->holes.emplace_back(layer, crossing);
      }
    }
    void deadStep(LayerID layer, SensorID sensor, const BoundParameters& state, const CovarianceFactors& /*factors*/) const
    {
      if (outward) {
        seen->deadLayers.push_back(layer);
        seen->deadSensors.push_back(sensor);
        seen->deadStateLayers.push_back(trackingGeometry().surface(state.surface).layer);
        seen->targetsBeforeDead.push_back(seen->targets.size());
      }
    }
  };
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  used[fixture.row(5U)] = kExclusive;
  const auto parameters = followParameters();
  const auto widths = widthBounds(fixture);
  const auto view = tracks.view();
  const auto observe = [&](const std::vector<std::uint8_t>& dead) {
    auto cells = toyCells().view();
    cells.dead = dead.data();
    std::vector<ToyProposal> proposals(1U);
    const FollowStage<Det> stage{&parameters, fixture.frame.get(), &trackingGeometry(), Propagator{}, view, used.data(), widths.data(), cells, proposals.data(), false, 0U};
    Seen seen;
    stage.follow(view.state[0], view.outwardState[0], view.clusters[0], view.count[0], proposals[0], Observer{{}, &seen});
    return std::pair{seen, proposals[0].outwardCount};
  };

  std::vector<std::uint8_t> dead(static_cast<std::size_t>(Det::nSensors), 0U);
  const auto [live, liveCount] = observe(dead);
  BOOST_TEST(liveCount == 0U);
  BOOST_TEST(live.deadLayers.empty());
  BOOST_REQUIRE(live.holes.size() == 1U);
  BOOST_TEST(live.holes[0].first == 5U);
  BOOST_TEST((live.holes[0].second == Crossing::kLive));

  const SensorID first = firstSensorOfLayer<Det>(5U);
  const SensorID end = firstSensorOfLayer<Det>(6U);
  for (SensorID sensor = first; sensor < end; ++sensor) {
    dead[sensor] = 1U;
  }
  const auto [past, pastCount] = observe(dead);
  BOOST_TEST(pastCount == 2U);
  BOOST_REQUIRE(past.holes.size() == 1U);
  BOOST_TEST(past.holes[0].first == 5U);
  BOOST_TEST((past.holes[0].second == Crossing::kDead));
  BOOST_REQUIRE(past.deadLayers.size() == 1U);
  BOOST_TEST(past.deadLayers[0] == 5U);
  BOOST_TEST((past.deadSensors[0] >= first && past.deadSensors[0] < end));
  BOOST_TEST(past.deadStateLayers[0] == 5U);
  // Layer 5 searched before the step, layers 6 and 7 after it.
  BOOST_TEST(past.targetsBeforeDead[0] == 1U);
  BOOST_REQUIRE(past.targets.size() == 3U);
  BOOST_TEST(past.targets[0] == 5U);
  BOOST_TEST(past.targets[1] == 6U);
  BOOST_TEST(past.targets[2] == 7U);
}

/// The dead sensor that counts is the one the track crosses, not any of its
/// layer's in the search's reach. The track and rows of
/// `ADeadLayerIsNoHoleAndTheRowsBeyondItAreTaken`, the helix crossing layer
/// 5 inside sensor S (its hit's). With S alone dead, its live neighbours
/// listed or not, the test is `Crossing::kDead`, the step lands on S and
/// rows 6 and 7 are taken. With every other sensor of layer 5 dead and S
/// live, the test is `Crossing::kLive`, a hole: no step onto a dead
/// neighbour the track does not cross, and the direction ends there.
BOOST_AUTO_TEST_CASE(OnlyTheDeadSensorTheTrackCrossesMakesTheStep)
{
  using namespace toybarrel8;
  struct Seen {
    std::vector<Crossing> holes;
    std::vector<SensorID> deadSensors;
  };
  struct Observer : follow::NoObserver {
    Seen* seen = nullptr;
    mutable bool outward = false;
    void begin(PropagationDirection direction) const { outward = direction == PropagationDirection::kForward; }
    void hole(LayerID layer, Crossing crossing) const
    {
      if (outward && layer == 5U) {
        seen->holes.push_back(crossing);
      }
    }
    void deadStep(LayerID /*layer*/, SensorID sensor, const BoundParameters& /*state*/, const CovarianceFactors& /*factors*/) const
    {
      if (outward) {
        seen->deadSensors.push_back(sensor);
      }
    }
  };
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  used[fixture.row(5U)] = kExclusive;
  const auto parameters = followParameters();
  const auto widths = widthBounds(fixture);
  const auto view = tracks.view();
  const auto observe = [&](const std::vector<std::uint8_t>& dead) {
    auto cells = toyCells().view();
    cells.dead = dead.data();
    std::vector<ToyProposal> proposals(1U);
    const FollowStage<Det> stage{&parameters, fixture.frame.get(), &trackingGeometry(), Propagator{}, view, used.data(), widths.data(), cells, proposals.data(), false, 0U};
    Seen seen;
    stage.follow(view.state[0], view.outwardState[0], view.clusters[0], view.count[0], proposals[0], Observer{{}, &seen});
    return std::pair{seen, proposals[0]};
  };

  const SensorID crossed = hits[5].surface;
  const SensorID first = firstSensorOfLayer<Det>(5U);
  const SensorID end = firstSensorOfLayer<Det>(6U);
  BOOST_REQUIRE((crossed >= first && crossed < end));

  std::vector<std::uint8_t> dead(static_cast<std::size_t>(Det::nSensors), 0U);
  dead[crossed] = 1U;
  const auto [alone, aloneProposal] = observe(dead);
  BOOST_REQUIRE(alone.holes.size() == 1U);
  BOOST_TEST((alone.holes[0] == Crossing::kDead));
  BOOST_REQUIRE(alone.deadSensors.size() == 1U);
  BOOST_TEST(alone.deadSensors[0] == crossed);
  BOOST_REQUIRE(aloneProposal.outwardCount == 2U);
  BOOST_TEST(aloneProposal.outward[0] == fixture.row(6U));
  BOOST_TEST(aloneProposal.outward[1] == fixture.row(7U));

  for (SensorID sensor = first; sensor < end; ++sensor) {
    dead[sensor] = sensor == crossed ? 0U : 1U;
  }
  const auto [others, othersProposal] = observe(dead);
  BOOST_REQUIRE(others.holes.size() == 1U);
  BOOST_TEST((others.holes[0] == Crossing::kLive));
  BOOST_TEST(others.deadSensors.empty());
  BOOST_TEST(othersProposal.outwardCount == 0U);
}

/// After a step onto a dead sensor the targets still listed past the dead
/// layer are kept, predicted again from the new state, beside the dead
/// layer's own links: as inward on the ITS from layer 5 with layer 4 dead,
/// whose list (4, 3, 2, 1, 0) layer 4's links (3) alone would cut to 3.
/// Each layer once, nearest first; one the new state cannot reach passed;
/// past the capacity, the old targets considered last left out.
BOOST_AUTO_TEST_CASE(PastADeadLayerTheTargetsStillListedAreKept)
{
  const auto target = [](LayerID layer, Scalar distance2) { return follow::Target{.distance2 = distance2, .layer = layer, .prediction = {}}; };
  const std::array<follow::Target, 5> fromFive{target(4U, 1.F), target(3U, 4.F), target(2U, 9.F), target(1U, 16.F), target(0U, 25.F)};
  const std::array<follow::Target, 1> fromFour{target(3U, 1.F)};
  // From layer 4's state: layer 1 nearer than 2 is out of order on purpose,
  // the list being sorted again; layer 0 unreachable.
  const auto predict = [&](LayerID layer, follow::Target& again) {
    if (layer == 0U) {
      return false;
    }
    again = target(layer, layer == 1U ? 2.F : 3.F);
    return true;
  };
  const auto relist = [&]<std::uint32_t Capacity>(std::integral_constant<std::uint32_t, Capacity>) {
    std::array<follow::Target, 8> list{};
    std::ranges::copy(fromFive, list.begin());
    const auto n = follow::relistPastDead<Capacity>(list.data(), static_cast<std::uint32_t>(fromFive.size()), 0U, fromFour.data(), static_cast<std::uint32_t>(fromFour.size()), predict);
    std::vector<LayerID> layers;
    for (std::uint32_t i = 0; i < n; ++i) {
      layers.push_back(list[i].layer);
    }
    return layers;
  };
  BOOST_TEST(relist(std::integral_constant<std::uint32_t, 8U>{}) == (std::vector<LayerID>{3U, 1U, 2U}), boost::test_tools::per_element());

  // At capacity: three targets in a list of three, the dead layer's own two
  // links (3, 2) and one of the old ones (1, then 0): 0 is left out.
  std::array<follow::Target, 3> full{target(4U, 1.F), target(1U, 16.F), target(0U, 25.F)};
  const std::array<follow::Target, 2> twoOwn{target(3U, 1.F), target(2U, 4.F)};
  const auto listed = follow::relistPastDead<3U>(full.data(), 3U, 0U, twoOwn.data(), 2U, [&](LayerID layer, follow::Target& again) {
    again = target(layer, layer == 1U ? 2.F : 3.F);
    return true;
  });
  BOOST_REQUIRE(listed == 3U);
  BOOST_TEST(full[0].layer == 3U);
  BOOST_TEST(full[1].layer == 1U);
  BOOST_TEST(full[2].layer == 2U);
}

/// A walk put back after a dead layer keeps nothing of what it saw past it.
/// The track and rows of `ADeadLayerIsNoHoleAndTheRowsBeyondItAreTaken`, with
/// layer 5 dead and layer 6's row taken: past the dead step layer 6 is a
/// live hole, over the iteration's budget of none. The walk is put back as
/// it came: its holes with it, so it ends for want of a row, not on holes.
BOOST_AUTO_TEST_CASE(AWalkPutBackAfterADeadLayerKeepsNoHoleFromPastIt)
{
  using namespace toybarrel8;
  struct Observer : follow::NoObserver {
    std::vector<std::pair<LayerID, Crossing>>* holes = nullptr;
    FollowEnd* outwardEnd = nullptr;
    mutable bool outward = false;
    void begin(PropagationDirection direction) const { outward = direction == PropagationDirection::kForward; }
    void hole(LayerID layer, Crossing crossing) const
    {
      if (outward) {
        holes->emplace_back(layer, crossing);
      }
    }
    void end(FollowEnd why) const
    {
      if (outward) {
        *outwardEnd = why;
      }
    }
  };
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  used[fixture.row(5U)] = kExclusive;
  used[fixture.row(6U)] = kExclusive;
  std::vector<std::uint8_t> dead(static_cast<std::size_t>(Det::nSensors), 0U);
  for (SensorID sensor = firstSensorOfLayer<Det>(5U); sensor < firstSensorOfLayer<Det>(6U); ++sensor) {
    dead[sensor] = 1U;
  }
  const auto parameters = followParameters();
  const auto widths = widthBounds(fixture);
  const auto view = tracks.view();
  auto cells = toyCells().view();
  cells.dead = dead.data();
  std::vector<ToyProposal> proposals(1U);
  const FollowStage<Det> stage{&parameters, fixture.frame.get(), &trackingGeometry(), Propagator{}, view, used.data(), widths.data(), cells, proposals.data(), false, 0U};
  std::vector<std::pair<LayerID, Crossing>> holes;
  auto end = FollowEnd::kCapacity;
  stage.follow(view.state[0], view.outwardState[0], view.clusters[0], view.count[0], proposals[0], Observer{{}, &holes, &end});
  BOOST_TEST(proposals[0].outwardCount == 0U);
  BOOST_REQUIRE(holes.size() == 2U);
  BOOST_TEST((holes[0] == std::pair{LayerID{5U}, Crossing::kDead}));
  BOOST_TEST((holes[1] == std::pair{LayerID{6U}, Crossing::kLive}));
  BOOST_TEST((end == FollowEnd::kNoRow));
}

/// The sensor cells give the hole test no mask while no sensor is dead,
/// and the one `setDead` marks while one is; a dead map of another geometry
/// throws and changes nothing; `copyDead` carries the mask over.
BOOST_AUTO_TEST_CASE(TheSensorCellsReadNoMaskWhileNoSensorIsDead)
{
  using namespace toybarrel8;
  SensorCells<Det> cells(trackingGeometry());
  BOOST_TEST(cells.view().dead == nullptr);
  BOOST_TEST(!cells.anyDead());
  const std::array<SensorID, 2> dead{3U, static_cast<SensorID>(Det::nSensors - 1)};
  cells.setDead(dead);
  BOOST_REQUIRE(cells.view().dead != nullptr);
  BOOST_TEST(cells.view().dead[3] == 1U);
  BOOST_TEST(std::ranges::count(cells.dead(), std::uint8_t{1U}) == 2);
  const std::array<SensorID, 1> beyond{static_cast<SensorID>(Det::nSensors)};
  BOOST_CHECK_THROW(cells.setDead(beyond), std::out_of_range);
  BOOST_TEST(std::ranges::count(cells.dead(), std::uint8_t{1U}) == 2);
  SensorCells<Det> rebuilt(trackingGeometry());
  rebuilt.copyDead(cells);
  BOOST_TEST(rebuilt.view().dead != nullptr);
  BOOST_TEST(std::ranges::equal(rebuilt.dead(), cells.dead()));
  cells.setDead({});
  BOOST_TEST(cells.view().dead == nullptr);
  BOOST_TEST(std::ranges::none_of(cells.dead(), [](std::uint8_t one) { return one != 0U; }));
}

/// No sensor dead, a mask of zeros or none: the same follow both ways.
BOOST_AUTO_TEST_CASE(AMaskWithNoSensorDeadFollowsAsNone)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 2U, 4U, pool);
  const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  const std::vector<std::uint8_t> zeros(static_cast<std::size_t>(Det::nSensors), 0U);
  const auto none = followTrack(fixture, tracks, used, followParameters());
  BOOST_TEST(none.outwardCount + none.inwardCount != 0U);
  BOOST_TEST(sameProposal(none, followTrack(fixture, tracks, used, followParameters(), true, 0, 1U, zeros)));
}

/// The unconfirmed drop: row 6 taken, the follow takes row 5,
/// then crosses layer 6's sensor without a row, and drops row 5, which
/// nothing confirms; with every row free it reaches the last layer, beyond
/// which nothing is crossed, and keeps all three.
BOOST_AUTO_TEST_CASE(AnUnconfirmedLastRowIsDroppedAndOneWithNothingBeyondKept)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  used[fixture.row(6U)] = kExclusive;
  BOOST_TEST(followTrack(fixture, tracks, used, followParameters()).outwardCount == 0U);
  const std::vector<std::uint8_t> free(fixture.frame->size(), kFree);
  BOOST_TEST(followTrack(fixture, tracks, free, followParameters()).outwardCount == 3U);
}

/// The layout-end refusal (`followEndMaxSqrtDet`): a track
/// on layers 1-7 has room for one row, so its inward walk takes row 0 and
/// leaves through the capacity, at layer 0, which no link leads inward
/// from: the row goes where its update's sqrt|V| is above the key, stays
/// below it, and stays with the key 0. Outward, at
/// the last layer, the key never acts; inward, on a walk that stops at
/// layer 0 for want of targets, it does.
BOOST_AUTO_TEST_CASE(AtTheLayoutsEndAWidePredictionLosesItsLastRow)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 1U, 7U, pool);
  const auto [chi2, sqrtDet] = firstStep(fixture, tracks.view().state[0], fixture.row(0U), PropagationDirection::kBackward);
  auto parameters = followParameters();
  BOOST_REQUIRE(followTrack(fixture, tracks, used, parameters).inwardCount == 1U);
  parameters.followEndMaxSqrtDet = static_cast<Scalar>(0.99 * sqrtDet);
  BOOST_TEST(followTrack(fixture, tracks, used, parameters).inwardCount == 0U);
  parameters.followEndMaxSqrtDet = static_cast<Scalar>(1.01 * sqrtDet);
  BOOST_TEST((followTrack(fixture, tracks, used, parameters).inwardCount == 1U));
  parameters.followEndMaxSqrtDet = 0.F;
  BOOST_TEST((followTrack(fixture, tracks, used, parameters).inwardCount == 1U));

  parameters.followEndMaxSqrtDet = 1e-12F;
  const auto outward = followTrack(fixture, fittedTrack(fixture, 0U, 4U, pool), used, parameters);
  BOOST_TEST(outward.outwardCount == 3U);
  std::vector<std::uint8_t> outerTaken(fixture.frame->size(), kFree);
  outerTaken[fixture.row(7U)] = kExclusive;
  const auto inward = followTrack(fixture, fittedTrack(fixture, 2U, 6U, pool), outerTaken, parameters);
  BOOST_REQUIRE(inward.inwardCount == 1U);
  BOOST_TEST(inward.inward[0] == fixture.row(1U));
}

/// The density keep (`followKeepDensity`): row 6 taken, the outward walk takes row 5 and
/// crosses layer 6's sensor without a row, and the unconfirmed drop removes row 5 -- unless its
/// density g = exp(-chi2 / 2) / (2 pi sqrt|V|) is above the key: kept just
/// below g, dropped just above it or with the key 0.
/// Inward there is no drop: row 0 taken, the walk crosses layer 0's sensor
/// without a row and keeps row 1.
BOOST_AUTO_TEST_CASE(ADenseLastRowStaysOutwardWhereTheUnconfirmedDropWouldRemoveIt)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  used[fixture.row(6U)] = kExclusive;
  const auto [chi2, sqrtDet] = firstStep(fixture, tracks.view().outwardState[0], fixture.row(5U), PropagationDirection::kForward);
  const double density = std::exp(-0.5 * chi2) / (kTwoPi<double> * sqrtDet);
  auto parameters = followParameters();
  BOOST_TEST(followTrack(fixture, tracks, used, parameters).outwardCount == 0U);
  parameters.followKeepDensity = static_cast<Scalar>(0.99 * density);
  const auto kept = followTrack(fixture, tracks, used, parameters);
  BOOST_REQUIRE(kept.outwardCount == 1U);
  BOOST_TEST(kept.outward[0] == fixture.row(5U));
  parameters.followKeepDensity = static_cast<Scalar>(1.01 * density);
  BOOST_TEST((followTrack(fixture, tracks, used, parameters).outwardCount == 0U));
  parameters.followKeepDensity = 0.F;
  BOOST_TEST((followTrack(fixture, tracks, used, parameters).outwardCount == 0U));

  parameters.followKeepDensity = 1e-30F;
  std::vector<std::uint8_t> innerTaken(fixture.frame->size(), kFree);
  innerTaken[fixture.row(0U)] = kExclusive;
  innerTaken[fixture.row(7U)] = kExclusive;
  const auto inward = followTrack(fixture, fittedTrack(fixture, 2U, 6U, pool), innerTaken, parameters);
  BOOST_REQUIRE(inward.inwardCount == 1U);
  BOOST_TEST(inward.inward[0] == fixture.row(1U));
}

/// The lookahead on a clean track: a noise row beside the true one on layer 5, the
/// next layer confirms the true one.
BOOST_AUTO_TEST_CASE(TheConfirmationTakesTheTrueRowsOnACleanTrack)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(1.1, -0.02, 2.2);
  auto withNoise = hits;
  Hit noise = hits[5];
  noise.point = moved(noise.point, 0.002, 0.002);
  noise.loc0 += 0.002F;
  noise.loc1 += 0.002F;
  withNoise.push_back(noise);
  const Fixture fixture{withNoise};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  const auto proposal = followTrack(fixture, tracks, used, followParameters());
  BOOST_REQUIRE(proposal.outwardCount == 3U);
  for (std::uint32_t i = 0; i < 3U; ++i) {
    BOOST_TEST(proposal.outward[i] == fixture.row(5U + i));
  }
}

/// The lookahead where the smallest chi2 is wrong: the particle kinks at layer 5, its
/// rows 5-7 shifted in r phi by 12, 24 and 36 um; a noise row where its row
/// 5 would have been, nearer the prediction. The next layer confirms the
/// particle's row and refuses the noise row.
BOOST_AUTO_TEST_CASE(TheConfirmationTakesTheRowTheNextLayerConfirms)
{
  using namespace toybarrel8;
  auto hits = sensorHelixHits(1.1, -0.02, 2.2);
  const Hit noise = hits[5];
  hits = kinkedBeyond(std::move(hits), 4U, 0.006);
  hits.push_back(noise);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  const auto proposal = followTrack(fixture, tracks, used, followParameters());
  BOOST_REQUIRE(proposal.outwardCount == 3U);
  for (std::uint32_t i = 0; i < 3U; ++i) {
    BOOST_TEST(proposal.outward[i] == fixture.row(5U + i));
  }
}

/// The lookahead where nothing can confirm, on the last layer outward: two rows pass the
/// step, and it takes the smaller chi2, the true row, whichever of them comes
/// first in the frame.
BOOST_AUTO_TEST_CASE(UnconfirmedRowsRankByTheirChi2)
{
  using namespace toybarrel8;
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  bool decoyFirst = false;
  for (const bool decoyEarlier : {false, true}) {
    for (const double offset : {-0.0015, 0.0015}) {
      auto withDecoy = hits;
      Hit decoy = hits[7];
      decoy.point = moved(decoy.point, offset, offset);
      decoy.loc0 += static_cast<Scalar>(offset);
      decoy.loc1 += static_cast<Scalar>(offset);
      withDecoy.push_back(decoy);
      if (decoyEarlier) {
        std::swap(withDecoy[7], withDecoy[kLayers]);
      }
      const std::uint32_t trueCluster = decoyEarlier ? kLayers : 7U;
      const std::uint32_t decoyCluster = decoyEarlier ? 7U : kLayers;
      const Fixture fixture{withDecoy};
      decoyFirst = decoyFirst || fixture.row(decoyCluster) < fixture.row(trueCluster);
      const auto tracks = fittedTrack(fixture, 0U, 6U, pool);
      const std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
      const auto proposal = followTrack(fixture, tracks, used, followParameters());
      BOOST_REQUIRE(proposal.outwardCount == 1U);
      BOOST_TEST(proposal.outward[0] == fixture.row(trueCluster));
    }
  }
  BOOST_TEST(decoyFirst);
}

/// One time box for both directions: the road's rows at 30 ns, its outer
/// rows at 55 ns and its inner ones at 10 ns. Each fits the road's box
/// alone; once the outer rows have narrowed it, the inner ones no longer do.
BOOST_AUTO_TEST_CASE(TheDirectionsShareTheTimeBox)
{
  using namespace toybarrel8;
  auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    hits[layer].timeNS = 30.;
    if (layer < 3U) {
      hits[layer].timeNS = 10.;
    } else if (layer > 5U) {
      hits[layer].timeNS = 55.;
    }
  }
  const Fixture fixture{hits, 80.};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto tracks = fittedTrack(fixture, 3U, 5U, pool);
  const std::vector<std::uint8_t> free(fixture.frame->size(), kFree);
  const auto both = followTrack(fixture, tracks, free, followParameters());
  BOOST_TEST(both.outwardCount == 2U);
  BOOST_TEST(both.inwardCount == 0U);
  std::vector<std::uint8_t> outerTaken(fixture.frame->size(), kFree);
  outerTaken[fixture.row(6U)] = kExclusive;
  outerTaken[fixture.row(7U)] = kExclusive;
  const auto inward = followTrack(fixture, tracks, outerTaken, followParameters());
  BOOST_TEST(inward.outwardCount == 0U);
  BOOST_TEST(inward.inwardCount == 3U);
}

BOOST_AUTO_TEST_CASE(BiddingKeepsTheBetterTrackAndTruncatesTheOther)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(2.2, 0.015, 2.4);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  tracks.resize(2U);
  tracks.write(1U, tracks.read(0U));
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  Follow<Det> follow;
  follow.setMemoryPool(pool);
  BOOST_REQUIRE(followAll(fixture, followParameters(), tracks, used, follow) == StageStatus::kComplete);
  const auto proposals = follow.proposals();
  BOOST_REQUIRE(proposals.size() == 2U);
  BOOST_TEST(proposals[0].outwardCount == 3U);
  BOOST_TEST(proposals[1].outwardCount == 0U);
  const auto view = tracks.view();
  BOOST_TEST(view.count[0] == kLayers);
  BOOST_TEST(view.addedOutward[0] == 3U);
  BOOST_TEST(view.addedInward[0] == 0U);
  BOOST_TEST(view.count[1] == 5U);
  BOOST_TEST(view.addedOutward[1] == 0U);
  for (std::uint32_t layer = 5U; layer < kLayers; ++layer) {
    BOOST_TEST(used[fixture.row(layer)] == kExclusive);
  }
}

BOOST_AUTO_TEST_CASE(ARejectedRefitLeavesItsRowsFree)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(2.8, -0.01, 1.6);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  auto parameters = followParameters();
  std::ranges::fill(parameters.roadChi2MaxByNdf, -1.F);
  Follow<Det> follow;
  follow.setMemoryPool(pool);
  BOOST_REQUIRE(followAll(fixture, parameters, tracks, used, follow) == StageStatus::kComplete);
  BOOST_REQUIRE(follow.proposals().size() == 1U);
  BOOST_TEST(follow.proposals()[0].outwardCount == 0U);
  BOOST_TEST(tracks.view().count[0] == 5U);
  for (std::uint32_t layer = 5U; layer < kLayers; ++layer) {
    BOOST_TEST(used[fixture.row(layer)] == kFree);
  }
}

/// A refit the cut refuses for the whole extension keeps its longest
/// accepted prefix, and its rows only are marked.
BOOST_AUTO_TEST_CASE(ARefusedRefitKeepsItsLongestAcceptedPrefix)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(2.8, -0.01, 1.6);
  const Fixture fixture{hits};
  const auto pool = std::make_shared<BoundedMemoryResource>();
  auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  auto parameters = followParameters();
  // The track with all three outward rows refused, 2 * 8 - 5 degrees of
  // freedom; with two of them, and fewer, accepted.
  parameters.roadChi2MaxByNdf[(2U * kLayers) - kNBoundParams] = -1.F;
  Follow<Det> follow;
  follow.setMemoryPool(pool);
  BOOST_REQUIRE(followAll(fixture, parameters, tracks, used, follow) == StageStatus::kComplete);
  BOOST_REQUIRE(follow.proposals().size() == 1U);
  const auto view = std::as_const(tracks).view();
  BOOST_TEST(follow.proposals()[0].outwardCount == 2U);
  BOOST_TEST(view.count[0] == 7U);
  BOOST_TEST(view.addedOutward[0] == 2U);
  for (std::uint32_t layer = 5U; layer < kLayers; ++layer) {
    BOOST_TEST(used[fixture.row(layer)] == (layer < 7U ? kExclusive : kFree));
  }
}

/// The unconfirmed drop's row is not marked: it stays free after the passes.
BOOST_AUTO_TEST_CASE(AnUnconfirmedRowStaysFreeAfterThePasses)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  for (std::uint32_t layer = 0; layer <= 4U; ++layer) {
    used[fixture.row(layer)] = kExclusive;
  }
  used[fixture.row(6U)] = kExclusive;
  const auto pool = std::make_shared<BoundedMemoryResource>();
  auto tracks = fittedTrack(fixture, 0U, 4U, pool);
  Follow<Det> follow;
  follow.setMemoryPool(pool);
  BOOST_REQUIRE(followAll(fixture, followParameters(), tracks, used, follow) == StageStatus::kComplete);
  BOOST_TEST(std::as_const(tracks).view().count[0] == 5U);
  BOOST_TEST(used[fixture.row(5U)] == kFree);
}

/// The trim of an ambiguous last row: a second row within the gate on the outermost layer, 5 um
/// off the particle's, makes the follow's last row one of two passing: the
/// row is dropped and left free, the track refitted one row shorter; it stays
/// without the second row, and where the length after the follow would drop
/// the track one row shorter. With such a second row on the two outermost
/// layers, the new last row is tested again after the drop and dropped too.
BOOST_AUTO_TEST_CASE(AnAmbiguousLastRowIsTrimmedWhereTheTrackKeepsItsCuts)
{
  using namespace toybarrel8;
  const auto clean = sensorHelixHits(0.42, 0.025, 1.8);
  auto ambiguous = clean;
  Hit other = clean[kLayers - 1U];
  other.point = moved(other.point, 0.0005, 0.0005);
  other.loc0 += 0.0005F;
  other.loc1 += 0.0005F;
  ambiguous.push_back(other);
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto run = [&](const std::vector<Hit>& hits, std::uint32_t minAfter) {
    const Fixture fixture{hits};
    auto tracks = fittedTrack(fixture, 0U, 4U, pool);
    std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
    auto parameters = followParameters();
    parameters.minClustersAfterFollow = minAfter;
    Follow<Det> follow;
    follow.setMemoryPool(pool);
    BOOST_REQUIRE(followAll(fixture, parameters, tracks, used, follow) == StageStatus::kComplete);
    BOOST_REQUIRE(follow.proposals().size() == 1U);
    const auto view = std::as_const(tracks).view();
    return std::tuple{static_cast<std::uint32_t>(view.count[0]), static_cast<std::uint32_t>(follow.proposals()[0].outwardCount), static_cast<std::uint32_t>(view.addedOutward[0]), used[fixture.row(kLayers - 1U)]};
  };
  const auto [count, outward, added, last] = run(ambiguous, 0U);
  BOOST_TEST(count == kLayers - 1U);
  BOOST_TEST(outward == 2U);
  BOOST_TEST(added == 2U);
  BOOST_TEST(last == kFree);
  auto twice = ambiguous;
  Hit below = clean[kLayers - 2U];
  below.point = moved(below.point, 0.0005, 0.0005);
  below.loc0 += 0.0005F;
  below.loc1 += 0.0005F;
  twice.push_back(below);
  const auto [twiceCount, twiceOutward, twiceAdded, twiceLast] = run(twice, 0U);
  BOOST_TEST(twiceCount == kLayers - 2U);
  BOOST_TEST(twiceOutward == 1U);
  BOOST_TEST(twiceAdded == 1U);
  BOOST_TEST(twiceLast == kFree);
  using Case = std::tuple<std::vector<Hit>, std::uint32_t>;
  for (const auto& [hits, minAfter] : {Case{clean, 0U}, Case{ambiguous, kLayers}}) {
    BOOST_TEST_CONTEXT("rows " << hits.size() << ", length after the follow " << minAfter)
    {
      const auto [kept, keptOutward, keptAdded, keptLast] = run(hits, minAfter);
      BOOST_TEST(kept == kLayers);
      BOOST_TEST(keptOutward == 3U);
      BOOST_TEST(keptLast == kExclusive);
    }
  }
}

/// The trim at the inner end: a second row within the gate on the innermost layer, 5 um off the
/// particle's, makes the inward walk's last row one of two passing: the row is dropped and left
/// free, the track refitted one row shorter; without the second row the track keeps it.
BOOST_AUTO_TEST_CASE(AnAmbiguousFirstRowIsTrimmedLikeALastOne)
{
  using namespace toybarrel8;
  const auto clean = sensorHelixHits(0.42, 0.025, 1.8);
  auto ambiguous = clean;
  Hit other = clean[0];
  other.point = moved(other.point, 0.0005, 0.0005);
  other.loc0 += 0.0005F;
  other.loc1 += 0.0005F;
  ambiguous.push_back(other);
  const auto pool = std::make_shared<BoundedMemoryResource>();
  const auto run = [&](const std::vector<Hit>& hits) {
    const Fixture fixture{hits};
    auto tracks = fittedTrack(fixture, 3U, kLayers - 1U, pool);
    std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
    Follow<Det> follow;
    follow.setMemoryPool(pool);
    BOOST_REQUIRE(followAll(fixture, followParameters(), tracks, used, follow) == StageStatus::kComplete);
    BOOST_REQUIRE(follow.proposals().size() == 1U);
    const auto view = std::as_const(tracks).view();
    return std::tuple{static_cast<std::uint32_t>(view.count[0]), static_cast<std::uint32_t>(follow.proposals()[0].inwardCount), static_cast<std::uint32_t>(view.addedInward[0]), used[fixture.row(0U)]};
  };
  const auto [count, inward, added, first] = run(ambiguous);
  BOOST_TEST(count == kLayers - 1U);
  BOOST_TEST(inward == 2U);
  BOOST_TEST(added == 2U);
  BOOST_TEST(first == kFree);
  const auto [kept, keptInward, keptAdded, keptFirst] = run(clean);
  BOOST_TEST(kept == kLayers);
  BOOST_TEST(keptInward == 3U);
  BOOST_TEST(keptAdded == 3U);
  BOOST_TEST(keptFirst == kExclusive);
}

/// The passes add the rows in order -- inward ones first, then the road,
/// then the outward ones -- count them on the track, after what an earlier
/// follow added, and mark them.
BOOST_AUTO_TEST_CASE(TheFollowsPassesAddItsRowsToTheTrackAndMarkThem)
{
  using namespace toybarrel8;
  const auto hits = sensorHelixHits(0.42, 0.025, 1.8);
  const Fixture fixture{hits};
  std::vector<std::uint8_t> used(fixture.frame->size(), kFree);
  const auto pool = std::make_shared<BoundedMemoryResource>();
  auto tracks = fittedTrack(fixture, 2U, 5U, pool);
  for (std::uint32_t layer = 2; layer <= 5U; ++layer) {
    used[fixture.row(layer)] = kExclusive;
  }
  tracks.view().addedOutward[0] = 1U; // an earlier follow's row, kept in the count
  Follow<Det> follow;
  follow.setMemoryPool(pool);
  BOOST_REQUIRE(followAll(fixture, followParameters(), tracks, used, follow) == StageStatus::kComplete);
  const auto view = std::as_const(tracks).view();
  BOOST_TEST(view.count[0] == kLayers);
  BOOST_TEST(view.addedOutward[0] == 3U);
  BOOST_TEST(view.addedInward[0] == 2U);
  for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
    BOOST_TEST(view.clusters[0].index[layer] == fixture.row(layer));
    BOOST_TEST(used[fixture.row(layer)] == kExclusive);
  }
}

BOOST_AUTO_TEST_CASE(EverySensorIsListedAtItsCentre)
{
  const auto& toy = toybarrel8::trackingGeometry();
  const SensorCells<toybarrel8::Det> toyCells(toy);
  for (const auto& surface : toy.surfaces()) {
    BOOST_TEST(visitedAtItsCentre(toyCells, surface));
  }
  using Mixed = detectors::ToyBarrel4Disc8;
  const auto detector = toyGeometry<Mixed>();
  // On the heap: its material tables are too large for the stack.
  const auto mixedOwner = std::make_unique<const TrackingGeometry<Mixed>>(detector);
  const TrackingGeometry<Mixed>& mixed = *mixedOwner;
  const SensorCells<Mixed> mixedCells(mixed);
  std::uint32_t missed = 0U;
  for (const auto& surface : mixed.surfaces()) {
    missed += visitedAtItsCentre(mixedCells, surface) ? 0U : 1U;
  }
  BOOST_TEST(missed == 0U);
}

BOOST_AUTO_TEST_CASE(AQueryAtAFootprintsOuterEdgeVisitsItsSensor)
{
  // Each layer's outermost footprints in the second coordinate: a query at
  // their edge, with no reach, visits them; one beyond, none.
  const auto& toy = toybarrel8::trackingGeometry();
  const SensorCells<toybarrel8::Det> cells(toy);
  for (const auto& surface : toy.surfaces()) {
    const auto footprint = SensorCells<toybarrel8::Det>::footprint(surface, true);
    const auto phi = static_cast<Scalar>(footprint.phiCentre < 0. ? footprint.phiCentre + kTwoPi<double> : footprint.phiCentre);
    for (const double edge : {footprint.secondLow, footprint.secondHigh}) {
      BOOST_TEST(cells.view().anySensor(surface.layer, phi, 0.F, static_cast<Scalar>(edge), 0.F, [&](std::uint32_t id) { return id == surface.id; }));
    }
  }
  const auto& layer = cells.layers()[0];
  const Scalar beyond = layer.secondLow + (static_cast<Scalar>(layer.nSecond) * layer.secondBin) + 1.F;
  BOOST_TEST(!cells.view().anySensor(0U, 0.F, kPi<Scalar>, beyond, 0.F, [](std::uint32_t /*id*/) { return true; }));
}

} // namespace o2::gtrk
