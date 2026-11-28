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

/// \file ProgramOptions.h
/// \brief boost::program_options for GenericTracking's executables.
///
/// Boost's typed_value::notify dereferences an any_cast result that GCC cannot
/// prove non-null. GCC's -Wnull-dereference comes from its optimiser after the
/// code is inlined into the executable's translation unit, where the -isystem
/// of Boost's headers does not silence it.

#ifndef GTRK_BASE_PROGRAMOPTIONS_H_
#define GTRK_BASE_PROGRAMOPTIONS_H_

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
#include <boost/program_options.hpp>
#pragma GCC diagnostic pop

#endif // GTRK_BASE_PROGRAMOPTIONS_H_
