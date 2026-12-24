/* Copyright 2022-2026 The Regents of the University of California, through Lawrence
 *           Berkeley National Laboratory (subject to receipt of any required
 *           approvals from the U.S. Dept. of Energy). All rights reserved.
 *
 * This file is part of ImpactX.
 *
 * Authors: Axel Huebl
 * License: BSD-3-Clause-LBNL
 *
 * The tables of the nuclear cross sections are from PyORBIT3 (generated with MCNPX; the
 *   elastic cross section of copper at 3.5 MeV is interpolated),
 *   src/orbit/MaterialInteractions/cross_sections.cc, under the following license:
 *
 *   MIT License
 *
 *   Copyright (c) 2016 PyOrbit Collaboration
 *
 *   Permission is hereby granted, free of charge, to any person obtaining a copy
 *   of this software and associated documentation files (the "Software"), to deal
 *   in the Software without restriction, including without limitation the rights
 *   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 *   copies of the Software, and to permit persons to whom the Software is
 *   furnished to do so, subject to the following conditions:
 *
 *   The above copyright notice and this permission notice shall be included in all
 *   copies or substantial portions of the Software.
 *
 *   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 *   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 *   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 *   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 *   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 *   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 *   SOFTWARE.
 */
#include "Material.H"

#include <stdexcept>


namespace impactx::particles::material
{
namespace
{
    using namespace amrex::literals; // for _rt and _prt

    using Table = MaterialProperties::Table;

    /** Kinetic energy of the cross sections in MeV */
    constexpr Table energy = {
        0.5_prt, 1.0_prt, 1.5_prt, 2.0_prt, 2.5_prt, 3.0_prt, 3.5_prt, 4.0_prt, 4.5_prt,
        5.0_prt, 5.5_prt, 6.0_prt, 6.5_prt, 7.0_prt, 7.5_prt, 8.0_prt, 9.0_prt, 10.0_prt,
        11.0_prt, 12.0_prt, 13.0_prt, 14.0_prt, 15.0_prt, 17.5_prt, 20.0_prt, 22.5_prt,
        25.0_prt, 30.0_prt, 35.0_prt, 40.0_prt, 45.0_prt, 50.0_prt, 51.0_prt, 55.0_prt,
        60.0_prt, 70.0_prt, 80.0_prt, 90.0_prt, 100.0_prt, 110.0_prt, 120.0_prt, 140.0_prt,
        160.0_prt, 180.0_prt, 200.0_prt, 225.0_prt, 250.0_prt, 275.0_prt, 300.0_prt, 325.0_prt,
        350.0_prt, 375.0_prt, 400.0_prt, 500.0_prt, 700.0_prt, 1000.0_prt, 1500.0_prt,
        2000.0_prt, 2500.0_prt
    };
} // namespace

    MaterialProperties
    get_properties (Material material)
    {
        // Constants: S. Navas et al. (Particle Data Group), Phys. Rev. D 110, 030001 (2024),
        //   Atomic and Nuclear Properties of Materials
        MaterialProperties p;
        p.energy = energy;

        switch (material)
        {
        case Material::black:
            break;
        case Material::carbon:
            p.Z = 6.0_prt;
            p.A = 12.0107_prt;
            p.density = 2210.0_prt;
            p.X0 = 427.0_prt;
            p.I = 78.0_prt;
            p.dens_a = 0.2076_prt;
            p.dens_k = 2.9532_prt;
            p.dens_x0 = -0.009_prt;
            p.dens_x1 = 2.4817_prt;
            p.dens_C = 2.8926_prt;
            p.dens_delta0 = 0.14_prt;
            p.sigma_elastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.321_prt, 0.335_prt, 0.349_prt,
                0.363_prt, 0.377_prt, 0.386_prt, 0.395_prt, 0.404_prt, 0.413_prt, 0.423_prt,
                0.434_prt, 0.456_prt, 0.479_prt, 0.509_prt, 0.539_prt, 0.569_prt, 0.598_prt,
                0.628_prt, 0.685_prt, 0.743_prt, 0.783_prt, 0.822_prt, 0.878_prt, 0.915_prt,
                0.938_prt, 0.813_prt, 0.688_prt, 0.678_prt, 0.641_prt, 0.594_prt, 0.515_prt,
                0.448_prt, 0.392_prt, 0.345_prt, 0.305_prt, 0.272_prt, 0.214_prt, 0.167_prt,
                0.138_prt, 0.117_prt, 0.098_prt, 0.085_prt, 0.077_prt, 0.072_prt, 0.068_prt,
                0.067_prt, 0.066_prt, 0.067_prt, 0.077_prt, 0.09_prt, 0.102_prt, 0.108_prt,
                0.114_prt, 0.113_prt
            };
            p.sigma_inelastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt,
                0.013_prt, 0.078_prt, 0.131_prt, 0.175_prt, 0.212_prt, 0.244_prt, 0.271_prt,
                0.314_prt, 0.346_prt, 0.37_prt, 0.389_prt, 0.403_prt, 0.413_prt, 0.421_prt,
                0.432_prt, 0.434_prt, 0.432_prt, 0.427_prt, 0.412_prt, 0.394_prt, 0.376_prt,
                0.359_prt, 0.344_prt, 0.288_prt, 0.281_prt, 0.272_prt, 0.257_prt, 0.245_prt,
                0.235_prt, 0.228_prt, 0.223_prt, 0.22_prt, 0.223_prt, 0.213_prt, 0.212_prt,
                0.212_prt, 0.212_prt, 0.213_prt, 0.214_prt, 0.216_prt, 0.217_prt, 0.219_prt,
                0.221_prt, 0.223_prt, 0.229_prt, 0.246_prt, 0.261_prt, 0.261_prt, 0.257_prt,
                0.255_prt
            };
            break;
        case Material::aluminum:
            p.Z = 13.0_prt;
            p.A = 26.9815385_prt;
            p.density = 2699.0_prt;
            p.X0 = 240.1_prt;
            p.I = 166.0_prt;
            p.dens_a = 0.0802_prt;
            p.dens_k = 3.6345_prt;
            p.dens_x0 = 0.1708_prt;
            p.dens_x1 = 3.0127_prt;
            p.dens_C = 4.2395_prt;
            p.dens_delta0 = 0.12_prt;
            p.sigma_elastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.091_prt, 0.164_prt, 0.237_prt,
                0.311_prt, 0.384_prt, 0.428_prt, 0.473_prt, 0.518_prt, 0.562_prt, 0.607_prt,
                0.623_prt, 0.654_prt, 0.686_prt, 0.692_prt, 0.699_prt, 0.701_prt, 0.7_prt,
                0.7_prt, 0.707_prt, 0.714_prt, 0.737_prt, 0.761_prt, 0.832_prt, 0.905_prt,
                0.976_prt, 0.993_prt, 1.01_prt, 1.007_prt, 0.994_prt, 0.979_prt, 0.921_prt,
                0.854_prt, 0.786_prt, 0.72_prt, 0.658_prt, 0.601_prt, 0.49_prt, 0.382_prt,
                0.32_prt, 0.274_prt, 0.231_prt, 0.202_prt, 0.181_prt, 0.167_prt, 0.159_prt,
                0.153_prt, 0.151_prt, 0.151_prt, 0.17_prt, 0.198_prt, 0.22_prt, 0.232_prt,
                0.243_prt, 0.242_prt
            };
            p.sigma_inelastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.123_prt, 0.28_prt, 0.391_prt, 0.474_prt,
                0.537_prt, 0.587_prt, 0.626_prt, 0.658_prt, 0.684_prt, 0.705_prt, 0.722_prt,
                0.736_prt, 0.757_prt, 0.771_prt, 0.78_prt, 0.785_prt, 0.787_prt, 0.787_prt,
                0.786_prt, 0.777_prt, 0.764_prt, 0.749_prt, 0.732_prt, 0.699_prt, 0.667_prt,
                0.638_prt, 0.611_prt, 0.587_prt, 0.53_prt, 0.518_prt, 0.503_prt, 0.478_prt,
                0.456_prt, 0.437_prt, 0.422_prt, 0.41_prt, 0.402_prt, 0.397_prt, 0.394_prt,
                0.393_prt, 0.392_prt, 0.393_prt, 0.395_prt, 0.397_prt, 0.399_prt, 0.402_prt,
                0.405_prt, 0.408_prt, 0.411_prt, 0.415_prt, 0.438_prt, 0.457_prt, 0.46_prt,
                0.454_prt, 0.45_prt
            };
            break;
        case Material::iron:
            p.Z = 26.0_prt;
            p.A = 55.845_prt;
            p.density = 7874.0_prt;
            p.X0 = 138.4_prt;
            p.I = 286.0_prt;
            p.dens_a = 0.1468_prt;
            p.dens_k = 2.9632_prt;
            p.dens_x0 = -0.0012_prt;
            p.dens_x1 = 3.1531_prt;
            p.dens_C = 4.2911_prt;
            p.dens_delta0 = 0.12_prt;
            p.sigma_elastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.001_prt, 0.015_prt, 0.03_prt,
                0.045_prt, 0.059_prt, 0.109_prt, 0.159_prt, 0.209_prt, 0.259_prt, 0.309_prt,
                0.364_prt, 0.474_prt, 0.584_prt, 0.668_prt, 0.753_prt, 0.819_prt, 0.867_prt,
                0.915_prt, 0.964_prt, 1.013_prt, 1.03_prt, 1.047_prt, 1.063_prt, 1.075_prt,
                1.098_prt, 1.121_prt, 1.143_prt, 1.153_prt, 1.192_prt, 1.24_prt, 1.293_prt,
                1.306_prt, 1.289_prt, 1.25_prt, 1.198_prt, 1.137_prt, 0.984_prt, 0.777_prt,
                0.669_prt, 0.582_prt, 0.499_prt, 0.438_prt, 0.393_prt, 0.361_prt, 0.34_prt,
                0.325_prt, 0.317_prt, 0.314_prt, 0.346_prt, 0.389_prt, 0.425_prt, 0.444_prt,
                0.461_prt, 0.46_prt
            };
            p.sigma_inelastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.017_prt,
                0.174_prt, 0.301_prt, 0.404_prt, 0.49_prt, 0.562_prt, 0.623_prt, 0.676_prt,
                0.721_prt, 0.795_prt, 0.852_prt, 0.896_prt, 0.931_prt, 0.959_prt, 0.981_prt,
                0.999_prt, 1.028_prt, 1.044_prt, 1.05_prt, 1.05_prt, 1.04_prt, 1.021_prt,
                0.999_prt, 0.976_prt, 0.952_prt, 0.92_prt, 0.899_prt, 0.873_prt, 0.834_prt,
                0.79_prt, 0.753_prt, 0.719_prt, 0.698_prt, 0.685_prt, 0.672_prt, 0.677_prt,
                0.674_prt, 0.673_prt, 0.674_prt, 0.675_prt, 0.678_prt, 0.681_prt, 0.685_prt,
                0.689_prt, 0.693_prt, 0.697_prt, 0.679_prt, 0.71_prt, 0.735_prt, 0.744_prt,
                0.74_prt, 0.739_prt
            };
            break;
        case Material::copper:
            p.Z = 29.0_prt;
            p.A = 63.546_prt;
            p.density = 8960.0_prt;
            p.X0 = 128.6_prt;
            p.I = 322.0_prt;
            p.dens_a = 0.1434_prt;
            p.dens_k = 2.9044_prt;
            p.dens_x0 = -0.0254_prt;
            p.dens_x1 = 3.2792_prt;
            p.dens_C = 4.419_prt;
            p.dens_delta0 = 0.08_prt;
            p.sigma_elastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.009_prt, 0.017_prt,
                0.025_prt, 0.033_prt, 0.077_prt, 0.121_prt, 0.165_prt, 0.208_prt, 0.252_prt,
                0.31_prt, 0.426_prt, 0.541_prt, 0.634_prt, 0.726_prt, 0.8_prt, 0.855_prt,
                0.91_prt, 0.971_prt, 1.033_prt, 1.058_prt, 1.083_prt, 1.113_prt, 1.132_prt,
                1.156_prt, 1.161_prt, 1.165_prt, 1.175_prt, 1.216_prt, 1.268_prt, 1.337_prt,
                1.368_prt, 1.368_prt, 1.343_prt, 1.3_prt, 1.245_prt, 1.092_prt, 0.869_prt,
                0.752_prt, 0.657_prt, 0.565_prt, 0.496_prt, 0.446_prt, 0.41_prt, 0.384_prt,
                0.368_prt, 0.358_prt, 0.353_prt, 0.385_prt, 0.429_prt, 0.468_prt, 0.488_prt,
                0.505_prt, 0.504_prt
            };
            p.sigma_inelastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.063_prt,
                0.225_prt, 0.354_prt, 0.46_prt, 0.548_prt, 0.622_prt, 0.685_prt, 0.739_prt,
                0.786_prt, 0.862_prt, 0.92_prt, 0.966_prt, 1.003_prt, 1.032_prt, 1.055_prt,
                1.073_prt, 1.104_prt, 1.121_prt, 1.128_prt, 1.128_prt, 1.118_prt, 1.1_prt,
                1.077_prt, 1.053_prt, 1.029_prt, 0.986_prt, 0.966_prt, 0.942_prt, 0.902_prt,
                0.859_prt, 0.822_prt, 0.788_prt, 0.765_prt, 0.749_prt, 0.732_prt, 0.736_prt,
                0.733_prt, 0.732_prt, 0.732_prt, 0.734_prt, 0.737_prt, 0.74_prt, 0.744_prt,
                0.748_prt, 0.752_prt, 0.756_prt, 0.736_prt, 0.768_prt, 0.794_prt, 0.805_prt,
                0.804_prt, 0.806_prt
            };
            break;
        case Material::tantalum:
            p.Z = 73.0_prt;
            p.A = 180.94788_prt;
            p.density = 16650.0_prt;
            p.X0 = 68.2_prt;
            p.I = 718.0_prt;
            p.dens_a = 0.178_prt;
            p.dens_k = 2.7623_prt;
            p.dens_x0 = 0.2117_prt;
            p.dens_x1 = 3.4805_prt;
            p.dens_C = 5.5262_prt;
            p.dens_delta0 = 0.14_prt;
            p.sigma_elastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt,
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.004_prt, 0.011_prt,
                0.019_prt, 0.072_prt, 0.126_prt, 0.207_prt, 0.316_prt, 0.425_prt, 0.704_prt,
                0.982_prt, 1.124_prt, 1.266_prt, 1.401_prt, 1.506_prt, 1.586_prt, 1.593_prt,
                1.6_prt, 1.608_prt, 1.639_prt, 1.679_prt, 1.773_prt, 1.884_prt, 2.001_prt,
                2.109_prt, 2.198_prt, 2.261_prt, 2.255_prt, 1.984_prt, 1.831_prt, 1.679_prt,
                1.506_prt, 1.359_prt, 1.24_prt, 1.146_prt, 1.07_prt, 1.022_prt, 0.985_prt,
                0.963_prt, 0.997_prt, 1.053_prt, 1.119_prt, 1.186_prt, 1.193_prt, 1.192_prt
            };
            p.sigma_inelastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt,
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.012_prt, 0.286_prt,
                0.505_prt, 0.685_prt, 0.833_prt, 0.958_prt, 1.065_prt, 1.156_prt, 1.334_prt,
                1.462_prt, 1.557_prt, 1.628_prt, 1.723_prt, 1.779_prt, 1.81_prt, 1.825_prt,
                1.831_prt, 1.824_prt, 1.823_prt, 1.821_prt, 1.807_prt, 1.784_prt, 1.761_prt,
                1.736_prt, 1.705_prt, 1.676_prt, 1.629_prt, 1.604_prt, 1.591_prt, 1.578_prt,
                1.574_prt, 1.568_prt, 1.564_prt, 1.56_prt, 1.555_prt, 1.551_prt, 1.546_prt,
                1.541_prt, 1.549_prt, 1.599_prt, 1.641_prt, 1.666_prt, 1.669_prt, 1.674_prt
            };
            break;
        case Material::tungsten:
            p.Z = 74.0_prt;
            p.A = 183.84_prt;
            p.density = 19300.0_prt;
            p.X0 = 67.6_prt;
            p.I = 727.0_prt;
            p.dens_a = 0.1551_prt;
            p.dens_k = 2.8447_prt;
            p.dens_x0 = 0.2167_prt;
            p.dens_x1 = 3.496_prt;
            p.dens_C = 5.4059_prt;
            p.dens_delta0 = 0.14_prt;
            p.sigma_elastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt,
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.003_prt, 0.01_prt,
                0.017_prt, 0.067_prt, 0.118_prt, 0.197_prt, 0.305_prt, 0.412_prt, 0.694_prt,
                0.975_prt, 1.121_prt, 1.267_prt, 1.404_prt, 1.511_prt, 1.591_prt, 1.6_prt,
                1.61_prt, 1.618_prt, 1.649_prt, 1.689_prt, 1.782_prt, 1.893_prt, 2.01_prt,
                2.12_prt, 2.211_prt, 2.276_prt, 2.275_prt, 2.006_prt, 1.852_prt, 1.7_prt,
                1.526_prt, 1.378_prt, 1.258_prt, 1.163_prt, 1.09_prt, 1.037_prt, 1.0_prt,
                0.977_prt, 1.011_prt, 1.067_prt, 1.134_prt, 1.171_prt, 1.209_prt, 1.207_prt
            };
            p.sigma_inelastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt,
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.265_prt,
                0.489_prt, 0.672_prt, 0.823_prt, 0.951_prt, 1.059_prt, 1.152_prt, 1.334_prt,
                1.465_prt, 1.562_prt, 1.635_prt, 1.733_prt, 1.79_prt, 1.823_prt, 1.84_prt,
                1.846_prt, 1.84_prt, 1.839_prt, 1.838_prt, 1.825_prt, 1.804_prt, 1.782_prt,
                1.759_prt, 1.728_prt, 1.7_prt, 1.653_prt, 1.626_prt, 1.612_prt, 1.599_prt,
                1.594_prt, 1.588_prt, 1.583_prt, 1.578_prt, 1.573_prt, 1.568_prt, 1.562_prt,
                1.557_prt, 1.568_prt, 1.618_prt, 1.659_prt, 1.686_prt, 1.689_prt, 1.693_prt
            };
            break;
        case Material::platinum:
            p.Z = 78.0_prt;
            p.A = 195.084_prt;
            p.density = 21450.0_prt;
            p.X0 = 65.4_prt;
            p.I = 790.0_prt;
            p.dens_a = 0.1113_prt;
            p.dens_k = 3.0417_prt;
            p.dens_x0 = 0.1484_prt;
            p.dens_x1 = 3.6212_prt;
            p.dens_C = 5.4732_prt;
            p.dens_delta0 = 0.12_prt;
            p.sigma_elastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt,
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.002_prt, 0.007_prt,
                0.011_prt, 0.053_prt, 0.095_prt, 0.166_prt, 0.267_prt, 0.368_prt, 0.66_prt,
                0.951_prt, 1.11_prt, 1.268_prt, 1.414_prt, 1.527_prt, 1.611_prt, 1.628_prt,
                1.644_prt, 1.652_prt, 1.684_prt, 1.724_prt, 1.815_prt, 1.926_prt, 2.044_prt,
                2.159_prt, 2.257_prt, 2.33_prt, 2.344_prt, 2.082_prt, 1.93_prt, 1.776_prt,
                1.599_prt, 1.447_prt, 1.323_prt, 1.224_prt, 1.148_prt, 1.093_prt, 1.053_prt,
                1.029_prt, 1.063_prt, 1.12_prt, 1.188_prt, 1.226_prt, 1.265_prt, 1.263_prt
            };
            p.sigma_inelastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt,
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.176_prt,
                0.415_prt, 0.611_prt, 0.774_prt, 0.911_prt, 1.028_prt, 1.128_prt, 1.325_prt,
                1.467_prt, 1.573_prt, 1.653_prt, 1.762_prt, 1.827_prt, 1.866_prt, 1.888_prt,
                1.898_prt, 1.947_prt, 1.935_prt, 1.92_prt, 1.896_prt, 1.867_prt, 1.833_prt,
                1.799_prt, 1.762_prt, 1.729_prt, 1.678_prt, 1.658_prt, 1.649_prt, 1.641_prt,
                1.639_prt, 1.638_prt, 1.637_prt, 1.637_prt, 1.637_prt, 1.637_prt, 1.637_prt,
                1.638_prt, 1.633_prt, 1.684_prt, 1.727_prt, 1.755_prt, 1.758_prt, 1.763_prt
            };
            break;
        case Material::lead:
            p.Z = 82.0_prt;
            p.A = 207.2_prt;
            p.density = 11350.0_prt;
            p.X0 = 63.7_prt;
            p.I = 823.0_prt;
            p.dens_a = 0.0936_prt;
            p.dens_k = 3.1608_prt;
            p.dens_x0 = 0.3776_prt;
            p.dens_x1 = 3.8073_prt;
            p.dens_C = 6.2018_prt;
            p.dens_delta0 = 0.14_prt;
            p.sigma_elastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt,
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.001_prt, 0.004_prt,
                0.007_prt, 0.04_prt, 0.074_prt, 0.138_prt, 0.231_prt, 0.325_prt, 0.625_prt,
                0.925_prt, 1.097_prt, 1.27_prt, 1.426_prt, 1.545_prt, 1.633_prt, 1.659_prt,
                1.684_prt, 1.692_prt, 1.725_prt, 1.765_prt, 1.853_prt, 1.962_prt, 2.083_prt,
                2.203_prt, 2.309_prt, 2.392_prt, 2.423_prt, 2.17_prt, 2.02_prt, 1.865_prt,
                1.685_prt, 1.528_prt, 1.399_prt, 1.296_prt, 1.216_prt, 1.158_prt, 1.116_prt,
                1.09_prt, 1.124_prt, 1.181_prt, 1.251_prt, 1.291_prt, 1.33_prt, 1.328_prt
            };
            p.sigma_inelastic = {
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt,
                0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.0_prt, 0.09_prt,
                0.346_prt, 0.556_prt, 0.731_prt, 0.878_prt, 1.004_prt, 1.112_prt, 1.325_prt,
                1.479_prt, 1.594_prt, 1.682_prt, 1.803_prt, 1.877_prt, 1.922_prt, 1.948_prt,
                1.962_prt, 2.074_prt, 2.048_prt, 2.015_prt, 1.979_prt, 1.939_prt, 1.892_prt,
                1.845_prt, 1.801_prt, 1.762_prt, 1.706_prt, 1.695_prt, 1.691_prt, 1.69_prt,
                1.691_prt, 1.695_prt, 1.699_prt, 1.705_prt, 1.712_prt, 1.718_prt, 1.725_prt,
                1.733_prt, 1.711_prt, 1.763_prt, 1.807_prt, 1.836_prt, 1.84_prt, 1.845_prt
            };
            break;
        default:
            throw std::runtime_error("get_properties: unknown material");
        }

        return p;
    }

} // namespace impactx::particles::material
