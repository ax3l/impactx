.. _usage-python:

Parameters: Python
==================

This documents on how to use ImpactX as a Python script (``python3 run_script.py``).

.. tip::

   If you enjoy AI/LLM/agentic workflows, see our :ref:`AI (LLM)-Assisted Input File Design <ai_input_design>` section, too.

Collective Effects & Overall Simulation Parameters
--------------------------------------------------

.. py:class:: impactx.ImpactX

   This is the central simulation class.

   .. py:property:: particle_shape

      Control the particle B-spline order.

      The order of the shape factors (splines) for the macro-particles along all spatial directions: `1` for linear, `2` for quadratic, `3` for cubic.
      Low-order shape factors result in faster simulations, but may lead to more noisy results.
      High-order shape factors are computationally more expensive, but may increase the overall accuracy of the results.
      For production runs it is generally safer to use high-order shape factors, such as cubic order.

      :param int order: B-spline order ``1``, ``2``, or ``3``

   .. py:property:: n_cell

      The number of grid points along each direction on the coarsest level.

   .. py:property:: max_grid_size

      The maximum number of grid points per box (grid) along each direction, as a list with one entry per mesh-refinement level.
      The mesh is decomposed into boxes of at most this size.
      For best performance, aim for exactly one box per parallel (MPI) process, which is also one box per GPU on accelerated machines; ImpactX warns at the start of a run if the number of boxes does not match the number of processes.
      A direction that is also set through :py:attr:`~max_grid_size_x`, :py:attr:`~max_grid_size_y`, :py:attr:`~max_grid_size_z` or :py:attr:`~blocking_factor_x` keeps the per-direction value, no matter in which order the properties are assigned.
      Use the per-direction properties in that case.

   .. py:property:: max_grid_size_x

      The maximum number of grid points per box along ``x``, as a list with one entry per mesh-refinement level, overwriting :py:attr:`~max_grid_size`.
      This property is also set when assigning :py:attr:`~blocking_factor_x`.
      The per-direction value always wins over :py:attr:`~max_grid_size`, independent of the order of assignment, so assign this property to change ``x``.
      Analogous properties exist as ``max_grid_size_y`` and ``max_grid_size_z``.

   .. py:property:: blocking_factor_x

      The AMReX blocking factor for the ``x`` direction, as a list with one entry per mesh-refinement level.
      Box sizes are forced to be a multiple of this value, which must be a power of two.
      Setting this property also sets :py:attr:`~max_grid_size_x` to the same value, which preserves one box per process in the default decomposition; assign :py:attr:`~max_grid_size_x` afterwards to overwrite.
      Assigning the all-direction :py:attr:`~max_grid_size` does not overwrite it, since per-direction values always win.
      Analogous properties exist as ``blocking_factor_y`` and ``blocking_factor_z``.

   .. py:property:: max_level

      The maximum mesh-refinement level for the simulation.

   .. py:property:: finest_level

      The currently finest level of mesh-refinement used.
      This is always less or equal to :py:attr:`~max_level`.

   .. py:property:: domain

      The physical extent of the full simulation domain, relative to the reference particle position, in meters.
      When set, turns ``dynamic_size`` to ``False``.

      Note: particles that move outside the simulation domain are removed.

   .. py:property:: prob_relative

      This is a list with :pp:param:`amr.max_level` + 1 entries.

      By default, we dynamically extract the minimum and maximum of the particle positions in the beam.
      The field mesh spans, per direction, multiple times the maximum physical extent of beam particles, as given by this factor.
      The beam minimum and maximum extent are symmetrically padded by the mesh.
      For instance, ``1.2`` means the mesh will span 10% above and 10% below the beam;
      ``1.0`` means the beam is exactly covered with the mesh.

      Default: ``[3.0 1.0 1.0 ...]``.
      When set, turns ``dynamic_size`` to ``True``.

   .. py:property:: dynamic_size

      Use dynamic (``True``) resizing of the field mesh or static sizing (``False``).

   .. py:property:: strang_split

      Compose the collective effect kicks and the element transport in a second-order,
      time-symmetric Strang split (``True``, default) or to first order (``False``).
      See :pp:param:`algo.strang_split`.

   .. py:property:: space_charge

      The physical model of space charge used.

      Options:

      * ``False`` (default): space charge effects are not calculated.

      * ``"2D"``: Space charge forces are computed in the plane ``(x,y)`` transverse to the reference particle velocity, assuming the beam is long and unbunched.

      * ``"2p5D"``: Space charge forces are computed in the plane ``(x,y)`` transverse to the reference particle velocity, while the transverse space charge kicks are weighted by the
        longitudinal line density determined by charge deposition (2.5D model).  Longitudinal space charge kicks are determined by the derivative of the line charge density.

      * ``"Sliced2D"``: Space charge forces are computed in the plane ``(x,y)`` transverse to the reference particle velocity, separately for every slice of the beam along ``t`` (slice-by-slice 2D or 2.5D model).
        The transverse kick of a particle is interpolated linearly between the next two slices, and the longitudinal kick is the slope of the potential along the beam.

        Use this model for long beams in rings, if the center, size or shape of the beam changes along the beam, e.g., for painted beams and for transverse instabilities.
        If the beam has the same transverse distribution everywhere, ``"2p5D"`` gives the same result with less numerical noise and at lower costs.

        The number of slices is the third number in :py:attr:`~n_cell`.
        The slices must resolve all changes along the beam: use about 30 slices for the wavelength of an oscillation along the beam.
        With fewer slices, the numerical error differs between particles in and between the slices, which can damp an instability.

        For a beam that fills a ring, set :py:attr:`~particle_bc` to ``"periodic"`` and the circumference of the ring with :py:meth:`~impactx.ParticleContainer.set_bucket_length`.
        The slices then cover one period, and the beam has no ends.

        This model needs the ``"fft"`` :py:attr:`~poisson_solver` and does not support mesh refinement.
        It is supported only in particle tracking mode (when :pp:param:`algo.track = particles`).

      * ``"3D"``: Space charge forces are computed in three dimensions, assuming the beam is bunched.

        When running in envelope mode (when :pp:param:`algo.track = envelope`), this model currently assumes that ``<xy> = <yt> = <tx> = 0``.

      * ``"Ellipsoid3D"``: Calculate 3D space charge forces as if the beam was a uniformly charged ellipsoid with the same rms sizes.
        The ellipsoid is upright in :math:`(x,y,z)` in the rest frame of the beam.
        This is a fast and smooth model for bunches in proton and ion linacs, since it needs no mesh.
        This model is supported only in particle tracking mode (when :pp:param:`algo.track = particles`).

      * ``"Gauss3D"``: Calculate 3D space charge forces as if the beam was a Gaussian distribution.

      * ``"Gauss2p5D"``: Calculate 2.5D space charge forces as if the beam was a transverse Gaussian distribution.

        These models are supported only in particle tracking mode (when :pp:param:`algo.track = particles`).
        Ref.: J. Qiang, "Two-and-a-half dimensional symplectic space-charge solver", LBNL Report Number: LBNL-2001674 (2025).
        (This reference describes both 3D and 2.5D models.)

   .. py:property:: space_charge_gauss_nint

      Number of steps for computing the integrals (default: ``101``).

   .. py:property:: space_charge_gauss_taylor_delta

      Initial integral region to avoid integrand divergence at 0 (default: ``0.01``).

   .. py:property:: space_charge_gauss_charge_z_bins

      Number of bins (grid points) for longitudinal charge density deposition, at least ``2`` (default: ``129``).  Used by the Gauss2p5D space charge model.

   .. py:property:: space_charge_gauss_long_scale

      Longitudinal space charge scale for the Gauss2p5D, 2p5D and Sliced2D space charge models.
      This is an approximation that only influences the longitudinal momentum (``pt``) kick.
      If not set, it defaults to :math:`1.103 \cdot \gamma \cdot \sigma_z`, estimated in-situ from the
      current reduced beam characteristics (with :math:`\sigma_z` the RMS bunch length), which is a
      typical value when comparing to a 3D model.  This value minimizes the L2-norm of the error in
      the on-axis field Ez in the case of a long 3D Gaussian bunch.
      In a perfectly conducting pipe with a long bunch, where the bunch length in the
      rest frame is significantly larger than the pipe radius, it is recommended to set
      the longitudinal scale length to the pipe radius in the input file, or to include the
      walls of the pipe with :py:attr:`~space_charge_pipe_shape`.

   .. py:property:: space_charge_pipe_shape

      Cross section of a beam pipe with conducting walls, centered on the reference trajectory, for the 2D, 2p5D and Sliced2D space charge models in particle tracking.

      * ``"none"`` (default): no walls. The electric field of the beam extends to infinity.
      * ``"elliptical"``: an ellipse, or a circle for equal apertures.
      * ``"rectangular"``: a rectangle.

      The image charges on the walls act on the particles, and the image currents reduce this force to :math:`1/\gamma^2` of its electric part, as for the direct space charge force.
      This describes a pipe with a perfect conductivity.
      Fields that leave the pipe are not included, e.g., the constant part of the magnetic field of the beam in the poles of the magnets.

      The potential is zero on the walls.
      The longitudinal kick of the 2p5D and Sliced2D models thus does not use :py:attr:`~space_charge_gauss_long_scale`.

      The field mesh covers the beam as without a pipe, see :py:attr:`~prob_relative`, and does not need to cover the pipe.
      The force of the walls has an error of more than 1% if one aperture is more than 6 times larger than the other one.

      The walls do not remove particles.
      Use the aperture of the lattice elements to remove particles that hit the pipe, since the image charges are not calculated for particles outside of the pipe.

      Walls are not supported with mesh refinement.

      .. code-block:: python

         # a round beam pipe with a diameter of 20 cm
         sim.space_charge = "Sliced2D"
         sim.space_charge_pipe_shape = "elliptical"
         sim.space_charge_pipe_aperture_x = 0.1
         sim.space_charge_pipe_aperture_y = 0.1

      For a pipe that changes along the lattice, set these properties in a :py:attr:`~hook`, e.g., ``"before_element"``.

   .. py:property:: space_charge_pipe_aperture_x

      Horizontal half aperture (elliptical or rectangular) of the beam pipe, in meters.
      This is required for all shapes other than ``"none"``.

   .. py:property:: space_charge_pipe_aperture_y

      Vertical half aperture (elliptical or rectangular) of the beam pipe, in meters.
      This is required for all shapes other than ``"none"``.

   .. py:property:: space_charge_num_longitudinal_bins

      Number of bins (grid points) for longitudinal charge density deposition, at least ``2`` (default: ``100``).  Used by the 2p5D space charge model.

   .. py:property:: space_charge_apply_longitudinal_kick

      Enable or disable the longitudinal space charge kick of the Gauss2p5D, 2p5D and Sliced2D space charge models (default: ``True``).

   .. py:property:: poisson_solver

      The numerical solver to solve the Poisson equation when calculating space charge effects.
      Either ``"fft"`` (default) or ``"multigrid"``.

      Currently, the multigrid solver supports only 3D space charge.  The fft solver supports 2D, 2.5D or 3D space charge.

      * ``fft``: Poisson's equation is solved using an Integrated Green Function method (which requires FFT calculations).
        See these references for more details `Qiang et al. (2006) <https://doi.org/10.1103/PhysRevSTAB.9.044204>`__ (+ `Erratum <https://doi.org/10.1103/PhysRevSTAB.10.129901>`__).
        This requires the compilation flag ``-DImpactX_FFT=ON``.
        If mesh refinement (MR) is enabled, this FFT solver is used only on the coarsest level and a multi-grid solver is used on refined levels.
        The boundary conditions are assumed to be open.

      * ``multigrid``: Poisson's equation is solved using an iterative multigrid (MLMG) solver.
        See the `AMReX documentation <https://amrex-codes.github.io/amrex/docs_html/LinearSolvers.html#>`__ for details of the MLMG solver.

   .. py:property:: mlmg_relative_tolerance

      Default: ``1.e-7`` (DP) / ``1.e-4`` (SP)

      The relative precision with which the electrostatic space-charge fields should be calculated.
      More specifically, the space-charge fields are computed with an iterative Multi-Level Multi-Grid (MLMG) solver.
      This solver can fail to reach the default precision within a reasonable time.

   .. py:property:: mlmg_absolute_tolerance

      Default: ``0``, which means: ignored

      The absolute tolerance with which the space-charge fields should be calculated in units of :math:`V/m^2`.
      More specifically, the acceptable residual with which the solution can be considered converged.
      In general this should be left as the default, but in cases where the simulation state changes very
      little between steps it can occur that the initial guess for the MLMG solver is so close to the
      converged value that it fails to improve that solution sufficiently to reach the ``mlmg_relative_tolerance`` value.

   .. py:property:: mlmg_max_iters

      Default: ``100``

      Maximum number of iterations used for MLMG solver for space-charge fields calculation.
      In case if MLMG converges but fails to reach the desired self_fields_required_precision, this parameter may be increased.

   .. py:property:: mlmg_verbosity

      Default: ``1``

      The verbosity used for MLMG solver for space-charge fields calculation.
      Currently MLMG solver looks for verbosity levels from 0-5.
      A higher number results in more verbose output.

   .. py:property:: sort_intervals

      Default: ``4`` for the CUDA and HIP backends, otherwise ``-1``

      Sort the beam particles in each tile every this many slice steps, before charge deposition for space charge.
      If ``<=0``, particles are not sorted.
      See :pp:param:`algo.sort_intervals`.

   .. py:property:: sort_particles_for_deposition

      Default: ``True`` for the CUDA and HIP backends, otherwise ``False``

      Sort particles by cell for deposition (``True``), on the grid type :py:attr:`sort_idx_type`, or in bins of :py:attr:`sort_bin_size` cells (``False``).
      ``True`` is only available for the CUDA and HIP backends.
      See :pp:param:`algo.sort_particles_for_deposition`.

   .. py:property:: sort_idx_type

      Default: ``[0, 0, 0]``

      Grid type per direction that particles are sorted to if :py:attr:`sort_particles_for_deposition` is ``True``:
      ``0`` cell-centered, ``1`` node-centered, ``2`` in between.

   .. py:property:: sort_bin_size

      Default: ``[1, 1, 1]``

      Size of the sorting bins, in cells per direction, if :py:attr:`sort_particles_for_deposition` is ``False``.

   .. py:property:: csr

      Enable (``True``) or disable (``False``) Coherent Synchrotron Radiation (CSR) calculations (default: ``False``).

      Whether to calculate Coherent Synchrotron Radiation (CSR) effects (default: disabled).

      Currently, this is the 1D ultrarelativistic steady-state wakefield model (eq. 19 of
      `E. L. Saldin et al, NIMA 398, p. 373-394 (1997), DOI:10.1016/S0168-9002(97)00822-X <https://doi.org/10.1016/S0168-9002(97)00822-X>`__).

      .. note::

         CSR effects are only calculated for lattice elements that include bending, such as ``Sbend``, ``ExactSbend`` and ``CFbend``.

         CSR effects require the compilation flag ``-DImpactX_FFT=ON``.

   .. py:property:: csr_bins

      The number of bins along the longitudinal direction used for the CSR calculations, at least ``2`` (default: ``150``).

   .. py:property:: short_range_wakefields

      Enable (``True``) or disable (``False``) Short-range wakefield calculations (default: ``False``).

      Currently, this uses a 1D model based on user-specified tabulated single-particle wake functions.

      .. note::

         Short-range wakefield effects are only calculated for ``RFCavity`` elements, and only for the longitudinal wake.

         Short-range wakefield effects are only supported with particle tracking: ``track_envelope`` and ``track_reference`` raise a ``RuntimeError``.

         Short-range wakefield effects require the compilation flag ``-DImpactX_FFT=ON``.

   .. py:property:: wake_bins

      The number of bins along the longitudinal direction used for the short-range wakefield calculations, at least ``2`` (default: ``150``).

      The wakefield is sampled on the bin edges only, so a bin has to be short against the shortest length scale of the wakefield, which is not checked.
      Coarser bins overestimate the kick of a wakefield that decays with the separation.

   .. py:property:: isr

      Enable (``True``) or disable (``False``) Incoherent Synchrotron Radiation (ISR) calculations (default: ``False``).

      Whether to calculate Incoherent Synchrotron Radiation (ISR) effects (default: disabled).

      ISR effects are included in the simulation for bend lattice elements such as ``Sbend`` and ``CFbend``, and are especially important for electron or positron bunches at high energy.
      The effects of ISR include radiation reaction due to the stochastic emission of synchrotron radiation, resulting in mean energy loss and quantum excitation of the bunch.
      The model is based on:

      `F. Niel et al., Phys. Rev. E 97, 043209 (2018), DOI:10.1103/PhysRevE.97.043209 <https://doi.org/10.1103/PhysRevE.97.043209>`__

      However, a Taylor expansion is used to evaluate the dependence on the quantum parameter :math:`\chi`.  When :pp:param:`algo.isr_order = 1`, the model is equivalent to that described in:

      `J. M. Jowett, "Introductory Statistical Mechanics for Electron Storage Rings", AIP Conf. Proc. 153, 864-970 (1987), DOI:10.1063/1.36374 <https://doi.org/10.1063/1.36374>`__

      .. note::

         ISR effects are only calculated for lattice elements that include bending, such as ``Sbend``, ``ExactSbend`` and ``CFbend``.

   .. py:property:: isr_order

      The number of terms retained in the Taylor series for the functions :math:`g(\chi)` and :math:`h(\chi)` appearing in Niel et al, equations (25) and (41) describing quantum effects.

   .. py:property:: isr_on_ref_part

      Flag specifying whether ISR is to be applied to the reference particle.  When ``sim.isr_on_ref_part = False``, the reference particle does not lose energy due to radiation, and the
      mean energy of the beam particles will decrease.  This option is natural if the lattice optics, magnet settings, etc. are chosen without accounting for radiative energy loss.
      When ``sim.isr_on_ref_part = True``, the reference particle does lose energy due to radiation, and little centroid evolution is expected in the beam particles.  This option is natural if the lattice optics, magnet settings, etc. are chosen to account for radiative energy loss.

   .. py:property:: particle_bc

      The application of a non-trivial boundary condition for particles is currently supported only in the longitudinal direction (the local direction of motion as defined by the reference
      particle).  This parameter sets the type of particle boundary condition to be applied to the longitudinal coordinate, based on the value of parameter ``bucket_length``
      (see :py:meth:`~impactx.ParticleContainer.set_bucket_length`).

      The boundary condition acts on the particle coordinate :math:`t` (:math:`c\,\Delta t`, in m) and is applied at the end of each slice.
      A bucket of length :math:`L` (``bucket_length``) spans :math:`L/\beta_0` in :math:`t`, where :math:`\beta_0` is the normalized velocity of the reference particle at that slice:
      The domain is centered on the reference particle and extends to :math:`t = \pm L/(2\beta_0)`.

      Options:

      * ``"open"`` (default): no action is applied at the boundary.

      * ``"periodic"``: each particle's coordinate :math:`t` is treated modulo :math:`L/\beta_0` (phase wrapping).

      * ``"absorbing"``: a particle whose coordinate :math:`t` falls outside the domain is declared lost.

      * ``"reflecting"``: a particle whose coordinate :math:`t` crosses the boundary of the domain is reflected about that boundary, with reversed longitudinal momentum.

        .. note::

           The implementation works through linear order in the phase space variables.
           If you have the need for a more precise implementation of reflecting boundaries, please `open an issue <https://github.com/BLAST-ImpactX/impactx/issues/new>`__.

   .. py:property:: spin

      Enable (``True``) or disable (``False``) particle spin tracking (default: ``False``).

      Whether to track particle spin.
      Currently, the implementation of spin tracking is a work in progress, and this feature is not yet supported.

      Spin tracking uses the gyromagnetic anomaly of the reference particle.
      Set it via ``RefPart.set_species()`` or ``RefPart.set_gyromagnetic_anomaly()``.

   .. py:property:: diagnostics

      Enable (``True``) or disable (``False``) diagnostics generally (default: ``True``).
      Disabling this is mostly used for benchmarking.

   .. py:property:: slice_step_diagnostics

      Enable (``True``) or disable (``False``) diagnostics every slice step in elements  (default: ``True``).

      By default, diagnostics is performed at the beginning and end of the simulation.
      Enabling this flag will write diagnostics every step and slice step.

   .. py:property:: diag_file_prefix

      Root directory for diagnostic output (default: folder named ``"diags"``).

      Set to ``""`` or ``"."`` to write diagnostics in the current working directory.

      If a directory at ``diag_file_prefix`` already exists when a simulation starts,
      ImpactX renames it to ``<diag_file_prefix>.old.<suffix>`` to preserve prior results.
      This is skipped when ``diag_file_prefix`` resolves to the current working directory,
      the root directory, or an ancestor of the current working directory; in those cases
      new output is written alongside existing files.

   .. py:property:: diag_file_min_digits

      The minimum number of digits (default: ``6``) used for the step
      number appended to the diagnostic file names.

   .. py:property:: particle_lost_diagnostics_backend

      Diagnostics for particles lost in apertures.
      See the ``BeamMonitor`` element for backend values.

   .. py:property:: eigenemittances

      Enable (``True``) or disable (``False``) output of eigenemittances at every slice step in elements  (default: ``False``).

      If this flag is enabled, the 3 eigenemittances of the 6D beam distribution are computed and written as diagnostics.
      This flag is disabled by default to reduce computational cost.

   .. py:method:: init_grids()

      Initialize AMReX blocks/grids for domain decomposition & space charge mesh.

      This must come first, before particle beams and lattice elements are initialized.

      This also initializes AMReX, if it is not initialized yet.
      Note that ImpactX changes default parameters of the AMReX initialization.

   .. py:method:: finalize()

      Finalize the lattice elements, empty the lattice and release all data of this simulation.
      This is also called when the simulation object is destroyed.

      If ImpactX initialized AMReX, then this also finalizes AMReX.
      If AMReX was initialized by the caller, e.g., with ``amrex.space3d.initialize()``, then it stays initialized and the caller finalizes it.

   .. py:method:: add_particles(charge_C, distr, npart, spinv=None)

      Particle tracking mode: Generate and add n particles to the particle container.
      Note: Set the reference particle properties (charge, mass, energy) first.

      Will also resize the geometry based on the updated particle distribution's extent and then redistribute particles in according AMReX grid boxes.

      :param float charge_C: bunch charge (C)
      :param distr: distribution function to draw from (object from :py:mod:`impactx.distribution`)
      :param int npart: number of particles to draw
      :param SpinvMF spinv: optional spin distribution

   .. py:method:: init_envelope(ref, distr, intensity=None)

      Envelope tracking mode:
      Create a 6x6 covariance matrix from a distribution and then initialize the simulation for envelope tracking relative to a reference particle.

      :param ref: the reference particle (object from :py:class:`impactx.RefPart`)
      :param distr: distribution function (object from :py:mod:`impactx.distribution`)
      :param float intensity: the beam intensity, given as bunch charge (C) for 3D or beam current (A) for 2D space charge

   .. py:method:: particle_container()

      Access the beam particle container (:py:class:`impactx.ParticleContainer`).
      Deprecated: use :py:attr:`beam`.

   .. py:property:: beam

      Access the beam particle container (:py:class:`impactx.ParticleContainer`).

      For example, ``sim.beam.to_df(local=True)`` returns the local particles as a pandas DataFrame.
      See :ref:`usage-howto-python-particle-data` for further data-access recipes.

   .. py:property:: envelope

      Access the beam envelope (:py:class:`impactx.Envelope`: a 6x6 covariance matrix
      and beam intensity) used for envelope tracking.
      Only available after :py:meth:`init_envelope`.

   .. py:method:: rho(lev)

      Return the charge density :math:`\rho` on mesh-refinement level ``lev`` as a pyAMReX ``MultiFab``.
      Populated when space-charge is enabled (see :py:attr:`space_charge`).

      :param int lev: mesh-refinement level.

      .. note::

         Field data are populated by the space-charge solve at each slice step.
         They are most reliably read from inside a :py:attr:`hook` ``"after_element"`` callback
         (the element's last slice has just solved) or right after :py:meth:`track_particles` returns.
         See :ref:`usage-howto-python-field-data` and the
         `pyAMReX MultiFab guide <https://pyamrex.readthedocs.io/en/latest/usage/compute.html#fields>`__
         for indexing details.

   .. py:method:: phi(lev)

      Return the scalar potential :math:`\phi` on mesh-refinement level ``lev`` as a pyAMReX ``MultiFab``.
      Populated when space-charge is enabled.
      See lifetime caveats and indexing in :ref:`usage-howto-python-field-data`.

      :param int lev: mesh-refinement level.

   .. py:method:: space_charge_field(lev, comp)

      Return one Cartesian component of the space-charge force as a pyAMReX ``MultiFab``.

      :param int lev: mesh-refinement level.
      :param str comp: field component to access (``"x"``, ``"y"``, or ``"z"``).

      See lifetime caveats and indexing in :ref:`usage-howto-python-field-data`.

   .. py:method:: Geom(lev)

      Return the AMReX ``Geometry`` object for mesh-refinement level ``lev``.
      Useful to query the physical domain extent and cell sizes for field data.

   .. py:method:: boxArray(lev)

      Return the AMReX ``BoxArray`` for mesh-refinement level ``lev``.

   .. py:method:: DistributionMap(lev)

      Return the AMReX ``DistributionMapping`` for mesh-refinement level ``lev``.

   .. py:property:: lattice

      The accelerator lattice, a :py:class:`~impactx.elements.KnownElementsList`.
      See :py:mod:`impactx.elements` for the available elements.

   .. py:property:: periods

      The number of periods to repeat the lattice.

   .. py:property:: omp_threads

      Controls the number of OpenMP threads to use (ImpactX default: "nosmt").

      See the detailed `AMReX docs <https://amrex-codes.github.io/amrex/docs_html/InputsComputeBackends.html>`__ for details in the accepted values.

   .. py:property:: abort_on_warning_threshold

      (optional) Set to "low", "medium" or "high".
      Cause the code to abort if a warning is raised that exceeds the warning threshold.

   .. py:property:: abort_on_unused_inputs

      Set to ``1`` to cause the simulation to fail *after* its completion if there were unused parameters. (default: ``0`` for false)
      It is mainly intended for continuous integration and automated testing to check that all tests and inputs are adapted to API changes.

   .. py:property:: always_warn_immediately

      If set to ``1``, ImpactX immediately prints every warning message as soon as it is generated. (default: ``0`` for false)
      It is mainly intended for debug purposes, in case a simulation crashes before a global warning report can be printed.

   .. py:property:: verbose

      Controls how much information is printed to the terminal, when running ImpactX.
      ``0`` for silent, higher is more verbose. Default is ``1``.

   .. py:property:: tiny_profiler

      This parameter can be used to disable tiny profiling including CArena memory profiling at runtime.
      Default is ``True``.

   .. py:property:: memory_profiler

      This parameter can be used to disable tiny profiler's memory arena profiling at runtime.
      If ```tiny_profiler`` is ``False``, this parameter has no effects.
      Default is ``True``.

   .. py:property:: tiny_profiler_file

      If this parameter is empty (default), the output of tiny profiling is dumped on the default out stream of AMReX.
      If it's not empty, it specifies the file name for the output.
      Note that ``"/dev/null"`` is a special name that mean no output.

   .. py:method:: evolve()

      Run the main simulation loop (deprecated, use ``track_particles``)

   .. py:method:: track_particles()

      Run the particle tracking simulation loop.

   .. py:method:: track_envelope()

      Run the envelope tracking simulation loop.

      .. note::

         Our current envelope tracking implements ideal transfer maps, assuming always zero misalignments for translations.
         Element rotations are handled.
         Support for translations errors, non-zero envelope means, and feed-down effects in envelope tracking is in development.
         Until then, translations errors set on elements are silently ignored.

   .. py:method:: track_reference(ref)

      Run the reference orbit tracking simulation loop.

      :param ref: the reference particle (object from :py:class:`impactx.RefPart`)

   .. py:property:: hook

      User-defined function hooks that are called, e.g, during tracking.
      Supported hook locations names are:

      * ``"before_period"``: before each period (e.g., turn or channel period); this can also add the first particles of the beam
      * ``"after_period"``: after each period (e.g., turn or channel period)
      * ``"before_element"``: before each element is entered
      * ``"after_element"``: after each element is exited
      * ``"before_slice"``: before each element slice

      Example: Function hook that can be called before each turn (sim):

      .. code-block:: python3

         def hook_before_period(sim):
             beam = sim.beam
             turn = sim.tracking_period
             # Example: you could now manipulate elements in sim.lattice
             #          for the next turn.

         sim.hook["before_period"] = hook_before_period

      Full example: :ref:`Acceleration by RF Cavities <examples-rfcavity-ref-part-hook>`.

      See :ref:`usage-howto-python-extend` for more callback recipes.

   .. py:property:: tracking_step

      For tracking hooks/callbacks, a global step of the simulation.

      A state of internal simulation steps, increments also for space charge slice steps in elements.
      We start in "step 0" (initial state).

   .. py:property:: tracking_period

      For tracking hooks/callbacks, the period in the lattice (e.g., turn or channel period).

   .. py:property:: tracking_element

      For tracking hooks/callbacks, the element currently being tracked through.

      This is the element in the lattice, so a hook may retune it for the push that is
      about to happen:

      .. code-block:: python

         def before_element(sim):
             element = sim.tracking_element
             if element.name == "cavity":
                 element.phase = my_phase(sim.beam.ref)

         sim.hook["before_element"] = before_element

      An element placed at several positions is one element: a hook that reads a parameter
      it also writes sees the value left by the previous position.

   .. py:method:: resize_mesh()

      Resize the mesh :py:attr:`~domain` based on the :py:attr:`~dynamic_size` and related parameters.


.. py:class:: impactx.Envelope

   The beam envelope used for envelope (covariance) tracking: a 6x6 covariance
   matrix relative to a reference particle, plus an optional beam intensity.
   Created from a distribution by :py:meth:`impactx.ImpactX.init_envelope` and
   accessed (during or after :py:meth:`impactx.ImpactX.track_envelope`) via
   :py:attr:`impactx.ImpactX.envelope`.

   .. py:property:: envelope

      The 6x6 beam covariance matrix (a ``Map6x6``).

   .. py:property:: beam_intensity

      The beam intensity: bunch charge (C) for 3D or beam current (A) for 2D space charge.

   .. py:method:: beam_moments(ref)

      Calculate beam moments (position and momentum moments, emittances, Twiss
      functions, dispersion, ...) from this envelope's covariance matrix and a
      reference particle. The envelope counterpart of
      :py:meth:`impactx.ParticleContainer.beam_moments`.

      :param ref: the reference particle (object from :py:class:`impactx.RefPart`)
      :return: a dictionary of beam moments
      :rtype: dict[str, float]


.. py:class:: impactx.Config

      Configuration information on ImpactX that were set at compile-time.

   .. py:property:: have_mpi

      Indicates multi-process/multi-node support via the `message-passing interface (MPI) <https://www.mpi-forum.org>`__.
      Possible values: ``True``/``False``

      .. note::

         Particle beam particles are not yet dynamically load balanced.
         Please see the progress in `issue 198 <https://github.com/BLAST-ImpactX/impactx/issues/198>`__.

   .. py:property:: have_gpu

      Indicates GPU support.
      Possible values: ``True``/``False``

   .. py:property:: gpu_backend

      Indicates the available GPU support.
      Possible values: ``None``, ``"CUDA"`` (for Nvidia GPUs), ``"HIP"`` (for AMD GPUs) or ``"SYCL"`` (for Intel GPUs).

   .. py:property:: have_omp

      Indicates multi-threaded CPU support via `OpenMP <https://www.openmp.org>`__.
      Possible values: ``True``/``False```

      Set the environment variable ``OMP_NUM_THREADS`` to control the number of threads.

      .. warning::

         By default, OpenMP spawns as many threads as there are available physical CPU cores on a host.
         When MPI and OpenMP support are used at the same time, it can easily happen that one over-subscribes the available physical CPU cores.
         This will lead to a severe slow-down of the simulation.

         By setting appropriate `environment variables for OpenMP <https://www.openmp.org/spec-html/5.0/openmpch6.html>`__, ensure that the number of MPI processes (ranks) per node multiplied with the number of OpenMP threads is equal to the number of physical (or virtual) CPU cores.
         Please see our examples in the :ref:`high-performance computing (HPC) <install-hpc>` on how to run efficiently in parallel environments such as supercomputers.


Particles
---------

:py:class:`impactx.ParticleContainer` derives from a pyAMReX particle container.
Many bulk-access methods used to read or modify the beam in-memory (such as :py:meth:`~impactx.ParticleContainer.to_df` for a pandas DataFrame, or iterating over particle tiles) come from there.
For a full reference of the inherited compute API, see the `pyAMReX particles guide <https://pyamrex.readthedocs.io/en/latest/usage/compute.html#particles>`__.

For step-by-step recipes on how to access particle data live during a simulation, see :ref:`usage-howto-python-particle-data`.

.. py:class:: impactx.ParticleContainer

   Beam Particles in ImpactX.

   This class stores particles, distributed over MPI ranks.

   .. py:method:: clear(keep_mass=False, keep_charge=False)

      Empty the container and reset the reference particle.
      Lost particles that were collected before are kept, see :py:meth:`clear_lost_particles`.

      :param keep_mass: do not reset the reference particle mass
      :param keep_charge: do not reset the reference particle charge

   .. py:method:: clear_lost_particles(s_min=None)

      Remove the lost particles that were collected in all previous calls of :py:meth:`impactx.ImpactX.track_particles`.

      A simulation collects the particles that are lost, e.g., in apertures, over all tracking calls, and writes them to the output ``particles_lost`` at the end of each call.
      Use this function between tracking calls that do not continue each other, e.g., in a scan:

      .. code-block:: python

         sim.beam.clear(keep_mass=True, keep_charge=True)
         sim.beam.clear_lost_particles()

      :param s_min: remove only particles that were lost behind this position :math:`s` of the reference particle in m, by default all.
         For example, to track again from a position within the lattice.

   .. py:method:: add_n_particles(x, y, t, px, py, pt, qm, bunch_charge=None, w=None, sx=None, sy=None, sz=None)

      Add new particles to the container.

      Positions are in meters and momenta are normalized by the reference momentum (unitless), all relative to the reference particle (see :ref:`theory-coordinates-and-units`).
      At fixed :math:`s` (the default), ``t`` and ``pt`` are the time-of-flight :math:`c\,t` and the energy deviation :math:`p_t = -\Delta\gamma/(\beta_0\gamma_0)`.
      Inside an :py:meth:`at_fixed_t` block, they take the position :math:`z` and the momentum deviation :math:`p_z = \Delta(\beta_z\gamma)/(\beta_0\gamma_0)` instead.

      Either the charge (bunch_charge) of the particles added in this call, or the weight of each
      particle (w) must be provided.
      With ``bunch_charge``, each particle represents the same number of real particles with the charge of the reference particle, which must be set up before.

      .. note::

         This can only be used *after* the initialization (grids) have
         been created, meaning after the call to :py:meth:`ImpactX.init_grids`
         has been made in the ImpactX class.

      .. attention::

         In MPI-parallel simulations, ``beam.add_n_particles(...)`` is local to the MPI rank, spatial locality does not matter.
         Thus, you can add particles at any MPI rank, e.g., equally chuncked up for perfect load balancing.

         You do NOT want to add the same unique particle at multiple MPI ranks.
         If you use the ``bunch_charge`` argument, then it will be interpreted as the charge of particles on the current rank.

         When ImpactX needs to sort particles spatially, it will redistribute them over MPI ranks automatically during tracking.

      :param x: positions in x
      :param y: positions in y
      :param t: time-of-flight :math:`c\,t` in m (at fixed :math:`s`) or position :math:`z` in m (at fixed :math:`t`)
      :param px: momentum in x
      :param py: momentum in y
      :param pt: energy deviation :math:`p_t` (at fixed :math:`s`) or momentum deviation :math:`p_z` (at fixed :math:`t`), unitless
      :param qm: charge over mass in 1/eV
      :param bunch_charge: magnitude of the total charge of the particles added in this call in C
      :param w: weight of each particle: how many real particles to represent
      :param sx: spin component in x (optional; if provided, sy and sz must also be provided)
      :param sy: spin component in y (optional; if provided, sx and sz must also be provided)
      :param sz: spin component in z (optional; if provided, sx and sy must also be provided)

   .. py:property:: coord_system

      The coordinate system the particle data is currently in: :py:class:`impactx.CoordSystem` ``s`` (default) or ``t``.
      The longitudinal attributes are named after it: ``position_t`` and ``momentum_t`` at fixed :math:`s`, ``position_z`` and ``momentum_z`` at fixed :math:`t`.

   .. py:method:: at_fixed_t()

      Context manager that represents the particles at fixed :math:`t` inside a ``with`` block.

      On entry, the particles are transformed from fixed :math:`s` to fixed :math:`t`.
      When the block ends, normally or through an exception, they are transformed back to fixed :math:`s`.
      Inside the block, the attributes ``position_z`` and ``momentum_z`` replace ``position_t`` and ``momentum_t`` and hold :math:`z` and :math:`p_z`.
      The ``t`` and ``pt`` arguments of :py:meth:`add_n_particles` keep their names and take :math:`z` and :math:`p_z` inside the block.

      The transformation to fixed :math:`t` uses the reference energy ``ref.pt`` as the block starts, the transformation back to fixed :math:`s` uses ``ref.pt`` as the block ends.
      A block that changes the reference energy must write the particle coordinates relative to the updated reference particle.

      .. code-block:: python

         with sim.beam.at_fixed_t() as beam:
             ...  # read, modify or add particles at fixed t

      See :ref:`usage-howto-python-particle-data-fixed-t` for details.

      :return: this particle container, at fixed :math:`t` inside the block
      :raises RuntimeError: if the particles are not at fixed :math:`s` on entry (blocks cannot be nested), or if they were transformed out of fixed :math:`t` inside the block

   .. py:method:: ref_particle()

      Access the reference particle (:py:class:`impactx.RefPart`).
      Deprecated: use :py:attr:`ref`.

      :return: return a data reference to the reference particle
      :rtype: impactx.RefPart

   .. py:property:: ref

      Access the reference particle (:py:class:`impactx.RefPart`).

   .. py:method:: set_ref_particle(refpart)

      Set reference particle attributes.

      :param impactx.RefPart refpart: a reference particle to copy all attributes from

   .. py:method:: set_bucket_length(bucket_length)

      Set length of the longitudinal particle domain (e.g., length of the RF bucket in z), optionally provided for the application of particle boundary conditions (see :py:attr:`~impactx.ImpactX.particle_bc`).

      :param bucket_length: length of the longitudinal particle domain in m

   .. py:method:: beam_moments()

      Calculate beam moments at current ``s`` like the position and momentum moments of the particle distribution, as well as emittance and Twiss parameters.

      :return: beam properties with string keywords
      :rtype: dict

   .. py:property:: store_beam_moments

      In situ calculate and store the beam moments for every simulation step (default: ``False``).

   .. py:method:: beam_moments_history()

      Return the history of the beam moments on every step.

      :return: Pandas Dataframe of beam properties, including the global reference position s
      :rtype: Pandas Dataframe

   .. py:method:: reset_beam_moments_history()

      Reset the history of the beam moments

   .. py:method:: min_and_max_positions()

      Compute the min and max of the particle position in each dimension.

      :return: x_min, y_min, z_min, x_max, y_max, z_max
      :rtype: Tuple[float, float, float, float, float, float]

   .. py:method:: mean_and_std_positions()

      Compute the mean and std of the particle position in each dimension.

      :return: x_mean, x_std, y_mean, y_std, z_mean, z_std
      :rtype: Tuple[float, float, float, float, float, float]

   .. py:method:: redistribute()

      Redistribute particles in the current mesh in x, y, z.

   .. py:method:: to_df(local=True)

      Return all beam particles as a `pandas DataFrame <https://pandas.pydata.org/docs/user_guide/dsintro.html#dataframe>`__.

      Columns correspond to the particle attributes
      (``position_x``, ``position_y``, ``position_t``,
      ``momentum_x``, ``momentum_y``, ``momentum_t``,
      optional ``spin_x``, ``spin_y``, ``spin_z``,
      plus ``qm``, ``w``, and the AMReX-internal ``cpu`` and ``id``).
      Phase-space coordinates are relative to the reference particle (see :py:attr:`ref`).

      :param bool local: if ``True`` (default), only particles on the current MPI rank are returned.
                         If ``False``, particles are gathered to the root rank.
      :return: particle data as a ``pandas.DataFrame``, or ``None`` on ranks without particles.

      .. note::

         The returned DataFrame is a *copy* of the particle data; modifying it does not write back to the simulation.
         For in-place modification, iterate over particle tiles instead. See :ref:`usage-howto-python-particle-data` and
         the `pyAMReX particles guide <https://pyamrex.readthedocs.io/en/latest/usage/compute.html#particles>`__.

   .. py:attribute:: iterator

      Alias for :py:class:`impactx.ImpactXParIter`, the per-tile iterator used to access
      particle data on a mesh-refinement level without copying.
      The canonical usage is to import the iterator directly:

      .. code-block:: python

         from impactx import ImpactXParIter

         for pti in ImpactXParIter(sim.beam, level=0):
             soa = pti.soa().to_xp()  # NumPy (CPU) or CuPy (GPU)
             x = soa.real["position_x"]
             px = soa.real["momentum_x"]

      See :ref:`usage-howto-python-particle-data` for full usage examples and
      `pyAMReX particles <https://pyamrex.readthedocs.io/en/latest/usage/compute.html#particles>`__ for the underlying API.


.. py:class:: impactx.RefPart

   This struct stores the reference particle attributes stored in :py:class:`impactx.ParticleContainer`.

   .. py:property:: s

      integrated orbit path length, in meters

   .. py:property:: x

      horizontal position x, in meters

   .. py:property:: y

      vertical position y, in meters

   .. py:property:: z

      longitudinal position y, in meters

   .. py:property:: t

      clock time * c in meters

   .. py:property:: px

      momentum in x, normalized to mass*c, :math:`p_x = \gamma \beta_x`

   .. py:property:: py

      momentum in y, normalized to mass*c, :math:`p_x = \gamma \beta_x`

   .. py:property:: pz

      momentum in z, normalized to mass*c, :math:`p_x = \gamma \beta_x`

   .. py:property:: pt

      energy, normalized by rest energy, :math:`p_t = -\gamma`

   .. py:property:: gamma

      Read-only: Get reference particle relativistic gamma, :math:`\gamma = 1/\sqrt{1-\beta^2}`

   .. py:property:: beta

      Read-only: Get reference particle relativistic beta, :math:`\beta = v/c`

   .. py:property:: beta_gamma

      Read-only: Get reference particle :math:`\beta \cdot \gamma`

   .. py:property:: qm_ratio_SI

      Read-only: Get reference particle charge to mass ratio (C/kg)

   .. py:property:: radius_classical_m

      Read-only: Get reference particle classical radius (m), :math:`r_c = q^2 / (4 \pi \varepsilon_0 m c^2)`

   .. py:method:: reset(keep_mass=False, keep_charge=False)

      Reset the reference particle.

      :param keep_mass: do not reset the reference particle mass
      :param keep_charge: do not reset the reference particle charge

   .. py:method:: set_species(species_name)

      Set reference particle species by name.
      Sets charge, mass, and gyromagnetic anomaly for a known particle species.
      Returns the reference particle for chaining.

      Known species: ``electron``, ``positron``, ``proton``, ``Hminus``.
      For other species, set charge, mass, and gyromagnetic anomaly individually via
      :py:meth:`set_charge_qe`, :py:meth:`set_mass_MeV`, and :py:meth:`set_gyromagnetic_anomaly`.

      .. dropdown:: Species Constants
         :color: light
         :icon: info
         :animate: fade-in-slide-down

         .. literalinclude:: ../../../src/particles/ReferenceParticle.H
            :language: cpp
            :dedent: 12
            :start-after: // [known_species]
            :end-before: // [/known_species]

      :param str species_name: particle species name

      Example usage:

      .. code-block:: python

         ref = sim.beam.ref
         ref.set_species("electron").set_kin_energy_MeV(2.0e3)

   .. py:method:: set_charge_qe(charge_qe)

      Write-only: Set reference particle charge in (positive) elementary charges.

   .. py:method:: set_mass_MeV(massE)

      Write-only: Set reference particle rest mass (MeV/c^2).

   .. py:method:: set_kin_energy_MeV(kin_energy_MeV)

      Write-only: Set reference particle kinetic energy (MeV)

   .. py:method:: load_file(madx_file)

      Load reference particle information from a MAD-X file.

      .. warning::

         Our MAD-X parser is under active development and provided as a preview.
         Please check any loaded MAD-X beams very carefully.
         Please report your experience and bugs on `our issue tracker <https://github.com/BLAST-ImpactX/impactx/issues>`__.

      :param madx_file: file name to MAD-X file with a ``BEAM`` entry


.. py:class:: impactx.ImpactXParIter(particle_container, level)

   Per-tile iterator over the beam particle data on a mesh-refinement level.
   Yields direct (zero-copy) access to the particle Struct-of-Arrays on CPU or GPU and is the
   recommended way to access particles in performance-critical paths.

   :param impactx.ParticleContainer particle_container: the beam particle container (e.g. ``sim.beam``).
   :param int level: mesh-refinement level (typically ``0``).

   See :ref:`usage-howto-python-particle-data` for full usage examples and the
   `pyAMReX particles guide <https://pyamrex.readthedocs.io/en/latest/usage/compute.html#particles>`__
   for the underlying API.

.. py:class:: impactx.ImpactXParConstIter(particle_container, level)

   Read-only variant of :py:class:`impactx.ImpactXParIter`.


Initial Beam Phase Space Distributions
--------------------------------------

This module provides particle beam distributions that can be used to initialize particle beams in an :py:class:`impactx.ParticleContainer`.

.. note::

    For additional information, consult the documentation on :ref:`theory-collective-beam-distribution-input`.
    For **all** except the ``thermal`` distribution we allow input in two forms:

    1. Phase space ellipse axis intersections (ImpactX native)
    2. Courant-Snyder (Twiss) parameters

For the input from Twiss parameters in Python, please use the helper function ``twiss``:

.. autofunction:: impactx.twiss

For computing Fourier coefficients from on-axis field data (used by :py:class:`~impactx.elements.RFCavity`, :py:class:`~impactx.elements.SoftQuadrupole`, and :py:class:`~impactx.elements.SoftSolenoid`):

.. autofunction:: impactx.fourier_coefficients

.. py:class:: impactx.distribution.Gaussian(*, lambdaX, lambdaY, lambdaT, lambdaPx, lambdaPy, lambdaPt, muxpx=0.0, muypy=0.0, mutpt=0.0, meanX=0.0, meanY=0.0, meanT=0.0, meanPx=0.0, meanPy=0.0, meanPt=0.0, dispX=0.0, dispPx=0.0, dispY=0.0, dispPy=0.0, cutX=0.0, cutY=0.0, cutT=0.0)

   A 6D Gaussian distribution, optionally with truncation.
   The user may specify an independent cutoff in each phase plane (x,px), (y,py), and (t,pt).
   The cut is performed in normalized Courant-Snyder variables corresponding to the user-supplied second moments or Twiss functions.
   As a result, this is equivalent to a cut corresponding to the (linearized) action in each plane.
   A cutoff value of 0 means no truncation (default).

   :param lambdaX: phase space position axis intercept; for zero correlation, these are the related RMS sizes (in meters)
   :param lambdaY: see lambdaX
   :param lambdaT: see lambdaX
   :param lambdaPx: phase space momentum axis intercept; for zero correlation, these are the related normalized RMS momenta (in radians)
   :param lambdaPy: see lambdaPx
   :param lambdaPt: see lambdaPx
   :param muxpx: correlation length-momentum
   :param muypy: see muxpx
   :param mutpt: see muxpx
   :param meanX: mean value of x-coordinate
   :param meanY: see meanX
   :param meanT: see meanX
   :param meanPx: mean value of x-momentum
   :param meanPy: see meanPx
   :param meanPt: see meanPx
   :param dispX: beam horizontal dispersion (in meters)
   :param dispPx: beam horizontal dispersion derivative (dimensionless)
   :param dispY: see dispX
   :param dispPy: see dispPx
   :param cutX: number of sigma at which to cut the distribution in (x,px) (dimensionless); 0 means no cut
   :param cutY: number of sigma at which to cut the distribution in (y,py) (dimensionless); 0 means no cut
   :param cutT: number of sigma at which to cut the distribution in (t,pt) (dimensionless); 0 means no cut

.. py:class:: impactx.distribution.Kurth4D(*, lambdaX, lambdaY, lambdaT, lambdaPx, lambdaPy, lambdaPt, muxpx=0.0, muypy=0.0, mutpt=0.0, meanX=0.0, meanY=0.0, meanT=0.0, meanPx=0.0, meanPy=0.0, meanPt=0.0, dispX=0.0, dispPx=0.0, dispY=0.0, dispPy=0.0)

   A 4D Kurth distribution transversely + a uniform distribution
   in t + a Gaussian distribution in pt.

.. py:class:: impactx.distribution.Kurth6D(*, lambdaX, lambdaY, lambdaT, lambdaPx, lambdaPy, lambdaPt, muxpx=0.0, muypy=0.0, mutpt=0.0, meanX=0.0, meanY=0.0, meanT=0.0, meanPx=0.0, meanPy=0.0, meanPt=0.0, dispX=0.0, dispPx=0.0, dispY=0.0, dispPy=0.0)

   A 6D Kurth distribution.

   R. Kurth, Quarterly of Applied Mathematics vol. 32, pp. 325-329 (1978)
   C. Mitchell, K. Hwang and R. D. Ryne, IPAC2021, WEPAB248 (2021)

.. py:class:: impactx.distribution.KVdist(*, lambdaX, lambdaY, lambdaT, lambdaPx, lambdaPy, lambdaPt, muxpx=0.0, muypy=0.0, mutpt=0.0, meanX=0.0, meanY=0.0, meanT=0.0, meanPx=0.0, meanPy=0.0, meanPt=0.0, dispX=0.0, dispPx=0.0, dispY=0.0, dispPy=0.0)

   A K-V distribution transversely + a uniform distribution
   in t + a Gaussian distribution in pt.

.. py:class:: impactx.distribution.Empty

   This distribution sets all values to zero.

.. py:class:: impactx.distribution.Semigaussian(*, lambdaX, lambdaY, lambdaT, lambdaPx, lambdaPy, lambdaPt, muxpx=0.0, muypy=0.0, mutpt=0.0, meanX=0.0, meanY=0.0, meanT=0.0, meanPx=0.0, meanPy=0.0, meanPt=0.0, dispX=0.0, dispPx=0.0, dispY=0.0, dispPy=0.0)

   A 6D Semi-Gaussian distribution (uniform in position, Gaussian in momentum).

.. py:class:: impactx.distribution.Triangle(*, lambdaX, lambdaY, lambdaT, lambdaPx, lambdaPy, lambdaPt, muxpx=0.0, muypy=0.0, mutpt=0.0, meanX=0.0, meanY=0.0, meanT=0.0, meanPx=0.0, meanPy=0.0, meanPt=0.0, dispX=0.0, dispPx=0.0, dispY=0.0, dispPy=0.0)

   A triangle distribution for laser-plasma acceleration related applications.

   A ramped, triangular current profile with a Gaussian energy spread (possibly correlated).
   The transverse distribution is a 4D waterbag.

.. py:class:: impactx.distribution.Waterbag(*, lambdaX, lambdaY, lambdaT, lambdaPx, lambdaPy, lambdaPt, muxpx=0.0, muypy=0.0, mutpt=0.0, meanX=0.0, meanY=0.0, meanT=0.0, meanPx=0.0, meanPy=0.0, meanPt=0.0, dispX=0.0, dispPx=0.0, dispY=0.0, dispPy=0.0)

   A 6D Waterbag distribution.

.. py:class:: impactx.distribution.Thermal(*, k, kT, kT_halo, normalize, normalize_halo, halo=0.0)

   A 6D stationary thermal or bithermal distribution.

   .. py:method:: radial_cdf(bunch_charge, ref)

      Tabulated radial cumulative distribution functions (CDFs) that the particle radius is sampled from, on uniform bins in radius.
      A population with zero weight is never sampled and its table is zero.

      :param bunch_charge: bunch charge (C)
      :param ref: the reference particle
      :return: the radius in the beam rest frame (m), and the core and halo CDF at this radius, as a tuple of three lists

Initial Beam Spin Distribution
------------------------------

.. py:class:: impactx.distribution.SpinvMF(mux, muy, muz)

   A von Mises-Fisher (vMF) distribution on the unit 2-sphere.

   This is used for initializing particle spin. There is a natural bijective correspondence between vMF distributions and mean (polarization) vectors.

   The algorithm used here is a simplification of the algorithm described in:
   C. Pinzon and K. Jung, "Fast Python sampler of the von Mises Fisher distribution", in the special case of the 2-sphere. Additional references used include:

   - K. V. Mardia and P. E. Jupp, Directional Statistics, Wiley, 1999;
   - S. Kang and H-S. Oh, "Novel sampling method for the von Mises-Fisher distribution", Stat. and Comput. 34, 106 (2024), `DOI:10.1007/s11222-024-10419-3 <https://doi.org/10.1007/s11222-024-10419-3>`__

   The polarization vector ``(mux, muy, muz)`` must lie within the unit ball: its direction is the mean spin direction and its magnitude is the degree of polarization.
   A zero vector describes an unpolarized beam, with spins uniformly distributed on the unit sphere.

   :param mux: x component of the polarization vector
   :param muy: y component of the polarization vector
   :param muz: z component of the polarization vector


Lattice
-------

This module provides elements and methods for the accelerator lattice.

.. py:class:: impactx.elements.KnownElementsList

   The accelerator lattice: a ``list``-like sequence of elements.

   The lattice holds the element objects it is given, the way a Python list holds its
   items: changing an element changes what is tracked, and the same element may sit at
   several positions.

   Indexing, slicing, iteration, ``len()``, ``in``, ``insert()``, ``remove()``, ``index()``,
   ``count()``, ``del`` and ``reversed()`` are supported, alongside
   :py:meth:`~impactx.elements.KnownElementsList.append`,
   :py:meth:`~impactx.elements.KnownElementsList.extend`,
   :py:meth:`~impactx.elements.KnownElementsList.clear` and
   :py:meth:`~impactx.elements.KnownElementsList.pop_back`.

   ``in``, ``index()``, ``count()`` and ``remove()`` match on the element itself, so an
   element with the same parameters as another is not mistaken for it -- which is why
   ``element in lattice`` can be ``False`` while ``lattice == [element]`` is ``True``,
   see :ref:`element-comparison-methods`.

   Iteration and ``reversed()`` take a snapshot of the element references when the iterator
   is created. Later structural edits do not change its sequence, while parameter changes
   to those elements remain visible. This type supports the methods documented below;
   it does not implement the entire Python ``list`` API.

   .. seealso::

      :ref:`usage-howto-lattice-manipulation` walks through the workflows: repeating a
      cell, editing a lattice in place, building one lattice per run, and keeping a
      lattice for longer than the simulation that used it.

   .. note::

      Scripts written for earlier ImpactX versions may need an adjustment here, see the
      :ref:`Upgrade Guide <install-upgrade>`.

   .. py:method:: clear()

      Remove all elements from the lattice.

   .. py:method:: pop_back()

      Remove the last element of the lattice and return it.

   .. py:property:: generation

      How often the sequence of elements changed.

      Counts structural edits only: changing a parameter on an element that is already in
      the lattice does not move anything and does not change this. A selection taken with
      :py:meth:`select` compares this to notice that its positions went stale.

   .. py:method:: extend(elements)

      Add several elements to the end of the lattice.

   .. py:method:: append(element)

      Add an element to the end of the lattice.

   .. py:method:: insert(index, element)

      Insert an element before a position. The position is clamped to the ends, as for a
      ``list``.

   .. py:method:: remove(element)

      Remove the first position holding this element. Matches on the element itself, not on
      its parameters. Raises ``ValueError`` if the element is not in the lattice.

   .. py:method:: index(element)

      Return the first position holding this element. Matches on the element itself.
      Raises ``ValueError`` if the element is not in the lattice.

   .. py:method:: count(element)

      Return how many positions this element occupies. Matches on the element itself.

   .. py:method:: __contains__(element)

      ``element in lattice``: whether the lattice holds this very element. An element with
      the same parameters as another is not mistaken for it.

   .. py:method:: __reversed__()

      ``reversed(lattice)``: iterate the elements from the end.

   .. py:method:: __getitem__(index_or_slice)

      ``lattice[i]`` returns the element at a position, with negative indices as for a
      ``list``. ``lattice[a:b]`` returns a new lattice over the same elements.

   .. py:method:: __setitem__(index_or_slice, element_or_elements)

      ``lattice[i] = element`` replaces one position. ``lattice[a:b] = elements`` replaces a
      range, which may change the length.

   .. py:method:: __delitem__(index_or_slice)

      ``del lattice[i]`` and ``del lattice[a:b]`` remove positions. Other positions holding
      the same element are unaffected: this removes an occurrence, not the element.

   .. py:method:: load_file(filename, nslice=1, *, min_model="linear")

      Load and append a lattice file from MAD-X (.madx) or PALS (e.g., .pals.yaml) formats.

      The reader picks the *cheapest* ImpactX element that represents each imported
      element.
      ``min_model`` raises the lower gate of that choice, so that an imported lattice
      starts out with at least the requested level of physical fidelity
      (see :ref:`theory-assumptions`):

      * ``"linear"`` (default) uses the linear model
      * ``"paraxial"`` requires at least the chromatic ``Chr*`` models
      * ``"exact"`` requires at least the exact-Hamiltonian ``Exact*`` models

      A floor never *lowers* a model.
      An element that already requires a richer model, such as a thick octupole
      that only exists as ``ExactMultipole``, keeps it.
      Where a tier is not implemented for an element family, the next higher one is
      used.
      Where no model reaches the requested tier at all, the most faithful model
      available is used and a warning is emitted:

      .. list-table::
         :header-rows: 1
         :widths: 20 25 25 30

         * - MAD-X element
           - ``"linear"``
           - ``"paraxial"``
           - ``"exact"``
         * - ``DRIFT``
           - ``Drift``
           - ``ChrDrift``
           - ``ExactDrift``
         * - ``QUADRUPOLE``
           - ``Quad``
           - ``ChrQuad``
           - ``ExactQuad``
         * - ``SBEND``, ``RBEND``
           - ``Sbend`` / ``CFbend``
           - ``ExactSbend`` / ``ExactCFbend``
           - ``ExactSbend`` / ``ExactCFbend``
         * - ``DIPEDGE`` (and bend edges)
           - ``DipEdge(model="linear")``
           - ``DipEdge(model="nonlinear")``
           - ``DipEdge(model="nonlinear")``
         * - ``SOLENOID``
           - ``Sol``
           - ``ChrAcc(ez=0)``
           - ``ChrAcc(ez=0)`` (warns)
         * - ``SEXTUPOLE``, ``OCTUPOLE``, skew ``QUADRUPOLE``
           - ``ExactMultipole``
           - ``ExactMultipole``
           - ``ExactMultipole``

      A skew ``QUADRUPOLE`` reaches ``ExactMultipole`` at every floor because the
      reader translates a combined normal and skew quadrupole as one multipole,
      not because the cheaper tiers could not express it: a pure skew quadrupole
      is also a ``Quad`` or ``ChrQuad`` under a 45 degree ``rotation``.

      The paraxial ``SOLENOID`` is ``ChrAcc`` with ``ez=0``, which is the same
      hard-edge solenoid map for the reference particle and adds the chromatic
      dependence.
      ``Sol`` takes its strength per unit rigidity, as ``ks``, while ``ChrAcc``
      takes ``bz = ks * beta_gamma``, so the paraxial solenoid is pinned to the
      reference energy that the MAD-X ``BEAM`` command declares.
      Changing the reference energy after the import does not rescale it, and the
      reader warns when it applies this translation.
      Only a stated energy (``ENERGY``, ``PC``, ``GAMMA``, ``BETA`` or ``BRHO``) is used: MAD-X defaults it to 1 GeV, so a lattice without one keeps ``Sol`` at every floor.

      Elements that MAD-X itself defines as thin (``MULTIPOLE``, ``KICKER``,
      ``RFCAVITY``, ``NLLENS``) and structural elements (``MARKER``, apertures,
      monitors) have no model tiers, so the kick or map they translate into is
      the same at every floor.
      Their *length*, however, is carried by drifts that the reader adds around
      that kick, and those follow ``min_model`` like any other drift.
      A finite-length ``RFCAVITY``, for example, becomes
      ``ExactDrift`` + ``ShortRF`` + ``ExactDrift`` at ``min_model="exact"``.
      The same applies to the drifts emitted for ``COLLIMATOR``, ``INSTRUMENT``,
      ``PLACEHOLDER`` and for a ``MONITOR`` with ``L > 0``.

      .. warning::

         Our MAD-X and PALS parsers are under active development and provided as a preview.
         Please check any loaded lattice files very carefully.
         Please report your experience and bugs on `our issue tracker <https://github.com/BLAST-ImpactX/impactx/issues>`__.

      .. seealso::

         *synmadx*, our :ref:`alternative MAD-X parser <usage-python-synmadx>` ported from Synergia.

         :py:meth:`impactx.elements.FilteredElementsList.replace_with_drifts` uses the
         same ``"linear"``/``"paraxial"``/``"exact"`` vocabulary for its ``model``
         parameter.

      :param filename: filename to file with beamline elements
      :param nslice: number of slices used for the application of collective effects
      :param min_model: lowest element model to translate into, one of ``"linear"``
         (default), ``"paraxial"`` or ``"exact"``

      **Example:**

      .. code-block:: python

         # import a lattice with at least exact-Hamiltonian element models
         sim.lattice.load_file("fodo.madx", nslice=25, min_model="exact")

   .. py:method:: from_pals(pals_line, nslice=1, *, min_model="linear")

      Load and append a lattice from a Particle Accelerator Lattice Standard (PALS) Python Line.

      :param pals_line: PALS Python Line with beamline elements
      :param nslice: number of slices used for the application of collective effects
      :param min_model: lowest element model to translate into, see
         :py:meth:`~impactx.elements.KnownElementsList.load_file`

   .. py:method:: select(kind=None, name=None)

      Filter elements by type and/or name.
      If both are provided, OR-based logic is applied.

      Returns references to original elements, allowing modification and chaining.
      Chained ``.select(...).select(...)`` selections are AND-filtered.

      :param kind: Element type(s) to filter by. Can be a string (e.g., ``"Drift"``), regex pattern (e.g., ``r".*Quad"``), element type (e.g., ``elements.Drift``), or list/tuple of these.
      :param name: Element name(s) to filter by. Can be a string, regex pattern, or ``list``/``tuple`` of these.
      :rtype: :py:class:`impactx.elements.FilteredElementsList`

      **Examples:**

      .. code-block:: python

         # Filter by element type
         drift_elements = lattice.select(kind="Drift")
         quad_elements = lattice.select(kind=elements.Quad)

         # Filter by regex pattern
         all_quads = lattice.select(kind=r".*Quad")  # matches Quad, ChrQuad, ExactQuad

         # Filter by name
         specific_elements = lattice.select(name="quad1")

         # Chain filters (AND logic)
         drift_named_d1 = lattice.select(kind="Drift").select(name="drift1")

         # A selection holds the lattice's elements, so changes apply to the lattice
         drift_elements[0].ds = 2.0

         # delete all drifts
         lattice.select(kind=r".*Drift").delete()

         # replace all Quads with drift equivalents
         lattice.select(kind=r".*Quad").replace_with_drifts()

   .. py:method:: get_kinds()

      Get all unique element types in the lattice.

      :return: List of unique element types (sorted by name)
      :rtype: list[type]

   .. py:method:: count_by_kind(kind_pattern)

      Count elements of a specific kind.

      :param kind_pattern: Element kind to count. Can be string (e.g., "Drift"), regex pattern (e.g., r".*Quad"), or element type (e.g., elements.Drift)
      :return: Number of elements of the specified kind
      :rtype: int

   .. py:method:: has_kind(kind_pattern)

      Check if list contains elements of a specific kind.

      :param kind_pattern: Element kind to check for. Can be string (e.g., "Drift"), regex pattern (e.g., r".*Quad"), or element type (e.g., elements.Drift)
      :return: True if at least one element of the specified kind exists
      :rtype: bool

   .. py:method:: transfer_map(ref, order="linear", fallback_identity_map=False)

      Calculate the end-to-end transfer map of the elements in the list.

      Currently only the linear transfer map is implemented (``order="linear"``);
      the ``order`` parameter is reserved for future higher-order extensions.
      In linear mode the 6x6 map is composed element by element, using each
      element's analytic per-slice linear transport map.

      Collective effects like space charge, Coherent/Incoherent Synchrotron
      Radiation (CSR/ISR), and wakefield effects are not applied here; the
      returned map describes the purely linear single-particle dynamics of the
      design lattice.

      Phase-space ordering in the returned matrix is ``(x, px, y, py, t, pt)``.

      .. dropdown:: Example
         :color: light
         :icon: info
         :animate: fade-in-slide-down

         .. literalinclude:: tests/python/test_lattice_optics.py
            :language: bash

      :param ref: reference particle at the starting s
      :param order: So far, only the calculation of linear transfer maps is supported.
      :param fallback_identity_map: For elements with an undefined transfer map in the lattice, assume the identity matrix.
      :return: The end-to-end transfer map of the lattice.
      :rtype: Map6x6

   .. py:method:: map_trace(ref)

      Trace the cumulative 6x6 linear transport map element by element.

      The reference particle is passed by value (intentional copy); the
      caller's reference particle is not modified in place. This matches the
      convention used by :py:meth:`~transfer_map`.

      This per-element trace is what :py:meth:`~impactx.impactx_pybind.ImpactX.twiss`
      consumes to transport Twiss functions through the lattice.

      If you only need the final cumulative map at the lattice exit, prefer
      :py:meth:`~transfer_map` instead of indexing the last entry of
      :py:meth:`~map_trace`.

      :param ref: A reference particle.
      :return: A list of dictionaries, one per lattice element plus a leading
               entry for the starting position. Each entry contains:

               * ``s``    -- integrated path length along the reference
                 orbit, in meters;
               * ``name`` -- user-supplied element name (empty string if not
                 named);
               * ``type`` -- element type string (e.g. ``"Drift"``,
                 ``"Quad"``, ``"Sbend"``);
               * ``M``    -- cumulative 6x6 linear transport map from the
                 start of the lattice to the exit of this element (a
                 ``Map6x6`` instance; call ``.to_numpy()`` for a standard
                 C-ordered NumPy array).

               The first entry always has the identity map at the starting
               ``s``; the last entry contains the same map as
               :py:meth:`~transfer_map`.
      :rtype: list[dict]

   .. py:method:: to_dicts()

      Serialize the lattice to a list of dictionaries.

      Each element is converted to a dictionary using its ``to_dict()`` method.
      The resulting list can be serialized to JSON, YAML, or other formats.

      .. note::

         This transforms the buggy ``.to_dict()`` keys of
         ``ExactSbend``, ``PlaneXYRot``, ``PRot`` and ``ThinDipole``
         to degrees, which by accident are written in radians.
         See this comment in
         `issue #1367 <https://github.com/BLAST-ImpactX/impactx/issues/1367#issuecomment-4160236826>`__.

      :return: List of element dictionaries
      :rtype: list[dict]

      **Example:**

      .. code-block:: python

         import json
         from impactx import elements

         lattice = elements.KnownElementsList([
             elements.Drift(ds=1.0, name="d1"),
             elements.Quad(ds=0.5, k=2.0, name="q1"),
         ])

         # Serialize to JSON
         with open("lattice.impactx.json", "w") as f:
             json.dump(lattice.to_dicts(), f, indent=2)

   .. py:method:: from_dicts(dicts)

      Load and append elements from a list of dictionaries.

      Each dictionary should be in the format produced by ``to_dict()``,
      containing at minimum a ``type`` key identifying the element class.

      :param dicts: List of element dictionaries
      :type dicts: list[dict]

      **Example:**

      .. code-block:: python

         import json
         from impactx import elements

         # Load from JSON
         with open("lattice.impactx.json") as f:
             data = json.load(f)

         lattice = elements.KnownElementsList()
         lattice.from_dicts(data)

   .. py:method:: to_py()

      Generate Python code that recreates this lattice.

      Returns a string containing a complete Python script with imports
      and a ``get_lattice()`` function that returns a KnownElementsList
      with all elements.

      .. note::

         Like ``to_dicts()``, this transforms the buggy ``.to_dict()`` keys of
         ``ExactSbend``, ``PlaneXYRot``, ``PRot`` and ``ThinDipole``
         from radians to degrees.

      :return: Python source code
      :rtype: str

      **Example:**

      .. code-block:: python

         from impactx import elements

         lattice = elements.KnownElementsList([
             elements.Drift(ds=1.0, name="d1"),
             elements.Quad(ds=0.5, k=2.0, name="q1"),
         ])

         # Generate Python code
         code = lattice.to_py()
         print(code)

         # Save to file
         with open("my_lattice.py", "w") as f:
             f.write(code)

         # Later, use the generated file:
         # from my_lattice import get_lattice
         # lattice = get_lattice()

   .. py:method:: __eq__(other)

      Element-wise equality.
      Number of elements and every pair of elements must compare equal under ``==``.

   .. py:method:: isclose(other, *, rtol=1e-12, atol=0.0, ignore_attributes=None)

      Tolerant element-wise comparison. Number of elements must match.
      For each pair of elements at the same index, calls the element's own ``isclose``.

      :param other: Any iterable of elements
         (:py:class:`~impactx.elements.KnownElementsList`,
         :py:class:`~impactx.elements.FilteredElementsList`, or plain ``list``).
      :param rtol: Relative tolerance (default ``1e-12``).
      :param atol: Absolute tolerance (default ``0.0``).
      :param ignore_attributes: ``to_dict()`` keys to skip when comparing each
         pair of elements. Accepts a single string or any iterable of strings.
         Forwarded to each element's ``isclose``; see
         :ref:`element-comparison-methods` for the full semantics, including
         the special ``"type"`` key for cross-variant comparisons.
      :rtype: bool

   .. py:method:: plot_survey(ref=None, ax=None, legend=True, legend_ncols=5, palette="cern-lhc")

      Plot over s of all elements in the KnownElementsList.

      A positive element strength denotes horizontal focusing (e.g. for quadrupoles) and bending to the right (for dipoles).  In general, this depends on both the sign of the field and the sign of the charge.

      Either populates the matplotlib axes in ax or creates a new axes containing the plot.

      :param ref: A reference particle, checked for the charge sign to plot focusing/defocusing strength directions properly.
      :param ax: A plotting area in matplotlib (called axes there).
      :param legend: Plot a legend if true.
      :param legend_ncols: Number of columns for lattice element types in the legend.
      :param palette: Color palette of the elements: ``"cern-lhc"``; ``"fnal-booster"`` with dipoles blue, quadrupoles red, sextupoles (multipoles) yellow and combined-function magnets green; or ``"fnal-iota"`` with dipoles blue, quadrupoles green, sextupoles (multipoles) yellow, nonlinear lenses red and RF cavities tan.

.. py:class:: impactx.elements.FilteredElementsList

   View returned by :py:meth:`~impactx.elements.KnownElementsList.select` on a
   :py:class:`~impactx.elements.KnownElementsList` or by chained ``.select()`` on a filtered view.
   Indexing returns the same element objects as the full lattice; assigning to fields updates the
   underlying list.

   A selection is a set of positions in the lattice, so it describes the lattice as it was
   when the selection was taken. Any edit that adds, removes or moves elements -- through
   the selection or directly on the lattice -- makes it stale, and using it afterwards
   raises. Take a new one with
   :py:meth:`~impactx.elements.KnownElementsList.select`. Changing an element's own
   parameters moves nothing and leaves selections usable.

   Mutating operations rewrite only the positions selected. Elements at other positions are
   left exactly as they are, keeping their identity, their Python subclass and their
   attributes. Every replacement is prepared and validated before any is installed.
   A failure during preparation or validation installs no replacements. Python callbacks,
   property getters and finalizers may make their own edits; those edits are not rolled back.
   If preparation changes the lattice, the stale selection is rejected before installation.

   Replacement methods return a new selection over the replaced positions. A finalizer
   that structurally edits the lattice as displaced elements are released can invalidate
   that selection before the method returns. In that case, take a new selection.

   If the selection is empty, ``delete`` is a no-op and ``replace_*`` return
   an empty ``FilteredElementsList``.

   .. py:method:: select(kind=None, name=None)

      Narrow this view with an additional AND filter. OR logic within a single call matches
      :py:meth:`~impactx.elements.KnownElementsList.select`.

      :param kind: Same meaning as for :py:meth:`~impactx.elements.KnownElementsList.select`.
      :param name: Same meaning as for :py:meth:`~impactx.elements.KnownElementsList.select`.
      :rtype: :py:class:`impactx.elements.FilteredElementsList`

   .. py:method:: delete()

      Remove all elements in the current selection from the underlying lattice. This is an
      edit, so it makes this view and every other live selection on that lattice stale.
      Call :py:meth:`~impactx.elements.KnownElementsList.select` on the underlying lattice again to obtain a new view.

      :rtype: None

   .. py:method:: replace_each(element, *, keep_name=True, keep_ds=False)

      Replace each selected element with a copy of ``element``. This is an edit, so it makes
      this selection and every other live selection on the same lattice stale. Returns a
      new filtered view over the same positions, subject to the finalizer caveat above.

      :param element: Element copied into each selected position (names and ``ds`` may be
         overridden; see below). A Python subclass of an element must define ``copy()`` to be
         used here, as :py:meth:`~impactx.elements.Drift.copy` does not know how to reproduce
         one.
      :param keep_name: If true (default), copy ``name`` from each replaced element when present.
      :param keep_ds: If true, copy segment length ``ds`` from each replaced element; otherwise
         ``ds`` comes from the template (default false).
      :rtype: :py:class:`impactx.elements.FilteredElementsList`

      **Examples:**

      .. code-block:: python

         # Replace quadrupoles; names kept, ds and k from template
         sim.lattice.select(kind="Quad").replace_each(
             elements.Quad(name="tpl", ds=0.1, k=1.5)
         )

         # Same but keep ds from the replaced elements (only k from template)
         sim.lattice.select(kind="Quad").replace_each(
             elements.Quad(name="tpl", ds=0.1, k=1.5), keep_ds=True
         )

   .. py:method:: replace_with_drifts(*, model="match", keep_alignment=True, keep_aperture=False)

      Replace each selected element with a drift of the chosen physics family. Names and ``ds``
      are always taken from the replaced element. Invalidates this selection and every other
      live selection on the same lattice. Returns a new filtered view over the same positions,
      subject to the finalizer caveat above.

      :param model: With ``"match"`` (default), the underlying element kind determines the
         physics family: linear elements become ``Drift``, paraxial elements become
         ``ChrDrift``, and exact elements become ``ExactDrift``. Python subclasses retain
         their underlying element's family, regardless of the subclass name. With
         ``"linear"``, ``"paraxial"``, or ``"exact"``, every selected slot uses that drift type.
      :param keep_alignment: If true (default), copy ``dx``, ``dy``, and ``rotation`` from each
         replaced element; otherwise zero them.
      :param keep_aperture: If true, copy ``aperture_x`` and ``aperture_y`` from each replaced
         element; otherwise zero them (default false).
      :rtype: :py:class:`impactx.elements.FilteredElementsList`

      **Examples:**

      .. code-block:: python

         # All Quads become drifts of the matching model
         sim.lattice.select(kind=r".*Quad").replace_with_drifts()

         # Clear alignment errors and apertures
         sim.lattice.select(kind=r".*Quad").replace_with_drifts(keep_alignment=False)

   .. py:method:: __eq__(other)

      Element-wise equality, with the same semantics as
      :py:meth:`impactx.elements.KnownElementsList.__eq__`. A filtered view
      compares equal to any iterable of elements (plain Python ``list``,
      :py:class:`~impactx.elements.KnownElementsList`, or another
      :py:class:`~impactx.elements.FilteredElementsList`) as long as the
      lengths and pairwise element comparisons match.

   .. py:method:: isclose(other, *, rtol=1e-12, atol=0.0, ignore_attributes=None)

      Tolerant element-wise comparison, with the same semantics as
      :py:meth:`impactx.elements.KnownElementsList.isclose`.
      ``ignore_attributes`` is forwarded to each element's ``isclose``.

.. _element-copy:

Copying a lattice element
^^^^^^^^^^^^^^^^^^^^^^^^^

.. py:method:: impactx.elements.Element.copy(**overrides)

   Return a new element with the same configuration.

   ``lattice.append(q)`` places ``q`` itself; ``lattice.append(q.copy())`` places a
   separate element. See :ref:`usage-howto-lattice-manipulation` for when each is wanted.

   Keyword arguments give the copy a different value for a parameter, so that one element
   supplies the values for many:

   .. code-block:: python

      scan = [quad.copy(k=k) for k in [0.8, 0.9, 1.0]]
      cavities = [rf] + [rf.copy(name=f"rf{i}") for i in range(2, 5)]

   Parameters that only mean something as a pair are given together, as the constructor
   takes them: ``cos_coefficients`` with ``sin_coefficients``, ``k_normal`` with
   ``k_skew``, and ``vertices_x`` with ``vertices_y``.

   Setting a parameter the element does not have raises ``AttributeError``, so a mistyped
   name is reported rather than quietly ignored.

   :param overrides: parameters whose value differs in the copy.
   :raises AttributeError: if a named parameter is not one the element has.
   :raises TypeError: if called on a Python subclass that does not define its own
      ``copy()``, since the subclass carries state that cannot be reproduced here.
   :raises ValueError: if an override changes a beam monitor setting shared with the original.

   .. note::

      A copy of a :py:class:`impactx.elements.BeamMonitor` does not inherit an
      already-open output file. Its ``alpha``, ``beta``, ``tn``, ``cn`` and
      ``nonlinear_lens_invariants`` settings are keyed by its name and shared with the
      original. Passing any of these as a ``copy()`` override raises ``ValueError``.
      Construct a monitor with a different name for independent settings.

.. _element-comparison-methods:

Common comparison methods on lattice elements
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Every lattice element class in :py:mod:`impactx.elements` supports the following value-based
comparison methods. They derive directly from each element's ``to_dict()`` output.

.. py:method:: impactx.elements.Element.__eq__(other)

   Value-based equality. Two elements are equal if they are instances of the
   same class and their ``to_dict()`` outputs match key-for-key. Float-valued
   fields are compared via ``==`` (so ``NaN != NaN``); list/matrix values are
   compared element-wise.

.. py:method:: impactx.elements.Element.isclose(other, *, rtol=1e-12, atol=0.0, ignore_attributes=None)

   Tolerant equality.
   Float-valued fields are compared via
   ``math.isclose(rel_tol=rtol, abs_tol=atol)``; lists/matrices of floats are compared
   element-wise. All other value types (ints, strings, ``None``) fall back to strict ``==``.
   Mismatched element types and foreign operands return ``False`` (unless ``"type"`` is
   listed in ``ignore_attributes``).

   :param other: Element to compare against.
   :param rtol: Relative tolerance forwarded to ``math.isclose`` / ``numpy.allclose``.
   :param atol: Absolute tolerance. Default ``0.0``.
   :param ignore_attributes: ``to_dict()`` keys to skip during the comparison.
      Accepts a single string or any iterable of strings. Useful when comparing
      loaded files where bookkeeping fields such as ``"name"`` should not
      affect the verdict. Including the special key ``"type"`` disables the
      same-class check, so e.g. :py:class:`~impactx.elements.Drift` and
      :py:class:`~impactx.elements.ExactDrift` can be compared on their common
      parameters; remaining keys must still match.
   :rtype: bool

   **Examples:**

   .. code-block:: python

      from impactx import elements

      a = elements.Drift(ds=1.0, name="d1")
      b = elements.Drift(ds=1.0 + 1e-15, name="d2")

      a == b      # False — name differs and ds differs by float noise
      a.isclose(b)                              # False — name still differs
      a.isclose(b, ignore_attributes="name")    # True

      # Compare a Drift to its exact-physics counterpart on common fields.
      lin = elements.Drift(ds=1.0)
      ex = elements.ExactDrift(ds=1.0)
      lin.isclose(ex, ignore_attributes=["type"])  # True

      # Lattice-wide comparison forwards ignore_attributes to each element.
      lattice_a.isclose(lattice_b, ignore_attributes=["name"])

.. py:function:: impactx.elements.isclose(a, b, *, rtol=1e-12, atol=0.0, ignore_attributes=None)

   Free-function form of :py:meth:`isclose`, equivalent to ``a.isclose(b, ...)``.
   Accepts either two elements or two iterables of elements
   (``KnownElementsList``, ``FilteredElementsList``, plain ``list``).

   .. code-block:: python

      from impactx import elements

      # two elements
      d1 = elements.Drift(ds=1.0, name="d1")
      d2 = elements.Drift(ds=1.0 + 1e-15, name="d2")
      elements.isclose(d1, d2, ignore_attributes="name")

      # two lattices (KnownElementsList, FilteredElementsList, or plain list)
      elements.isclose(lattice_a, lattice_b, ignore_attributes=["name"])


.. _usage-python-synmadx:

Synergia Migration Parser: synmadx
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

ImpactX's primary MAD-X importer is
:py:meth:`impactx.elements.KnownElementsList.load_file`.  ImpactX also ships
*synmadx*, a custom compatibility parser ported from
`Synergia <https://github.com/fnalacceleratormodeling/synergia2>`__ for users
migrating existing Synergia workflows.

.. warning::

   The synmadx reader has `known correctness and coverage issues
   <https://github.com/BLAST-ImpactX/impactx/issues/1584>`__.  Use the primary
   :py:meth:`impactx.elements.KnownElementsList.load_file` importer for new and
   general-purpose MAD-X workflows, and validate converted lattices carefully
   when using synmadx for migration. The synmadx reader may interpret
   undocumented syntax and non-conforming inputs differently than
   either MAD-X or the primary lattice importer.

.. note::

   synmadx is only available if ImpactX was compiled with the CMake option
   ``-DImpactX_SYNMADX=ON``, which needs `Boost <https://www.boost.org>`__ installed.

.. py:class:: impactx.synmadx.MadX_reader

   Read and parse a MAD-X file into a Synergia lattice.

   .. py:method:: parse(string)

      Parse MAD-X input given as a string.

      :param string: MAD-X statements to parse

   .. py:method:: get_lattice(line_name)
                  get_lattice(line_name, filename)

      Return the named beamline as a Synergia lattice, optionally reading and
      parsing a MAD-X file first.

      :param line_name: name of the beamline (line or sequence) to extract
      :param filename: path to a MAD-X (``.madx``) file

.. py:function:: impactx.synmadx.syn2_to_impactx(lattice, init_monitor=True, final_monitor=True, order=Order.exact)

   Convert a Synergia lattice parsed with synmadx into a list of ImpactX
   lattice elements.

   :param lattice: Synergia lattice, e.g., from :py:meth:`impactx.synmadx.MadX_reader.get_lattice`; must include a reference particle
   :param init_monitor: prepend a ``BeamMonitor`` that records the initial beam
   :param final_monitor: append a ``BeamMonitor`` that records the final beam
   :param order: tracking model used for the converted elements: ``Order.linear``, ``Order.chr`` (chromatic), or ``Order.exact``

.. py:function:: impactx.synmadx.unroll_impactx_lattice(lattice)

   Return a Python source string that recreates the given list of ImpactX
   elements, e.g., for saving a converted lattice to a file.

   :param lattice: a list of ImpactX lattice elements

See the :ref:`Simple Booster (synmadx MAD-X Parser) example <examples-simple-booster-synmadx>`
for a complete workflow.


Lattice Elements
----------------

Lattice elements expose multiple methods, including: (i) ``push(pc)`` to advance particles ``pc`` (e.g., ``sim.beam``),
(ii) ``push(cm, ref)`` to advance a covariance matrix ``cm``, (iii) ``transfer_map(ref)`` that returns the
element's analytic 6x6 linear transport map (phase-space ordering ``(x, px, y, py, t, pt)``) for the reference
particle ``ref``, (iv) ``reverse()`` to reverse the element in place, (v) ``to_dict()`` to serialize it, and
(vi) ``copy()`` to make a new element with the same configuration.
For an element with ``nslice`` > 1, the pushes and maps refer to a single ``ds/nslice`` slice.

Element parameters can be changed after construction, and a lattice tracks the elements it
holds, so an element can be retuned between runs:

.. code-block:: python

   quad = elements.Quad(ds=0.3, k=2.0)
   sim.lattice.append(quad)

   quad.k = 2.5          # applies to the next tracking run

Use ``copy()`` when a second, separately tunable element is wanted:

.. code-block:: python

   focus = elements.Quad(ds=0.3, k=2.0)
   defocus = focus.copy()
   defocus.k = -2.0

The elements carrying array-valued parameters (e.g., the soft-edge elements, the exact multipole
and combined-function bend, and the polygon aperture) expose those arrays as properties,
plus a setter that takes both at once. The two arrays of an element always have the same
length, so the paired setter is the one that can change that length:

.. code-block:: python

   cavity.cos_coefficients = new_cos            # same length as before
   cavity.set_coefficients(new_cos, new_sin)    # any length, applied together

   aperture.set_vertices(x, y)                  # closed outline: x[0] == x[-1], y[0] == y[-1]

.. _usage-python-aperture-convention:

Many elements take a transverse aperture via ``aperture_x`` and ``aperture_y``: the ``Aperture``
collimator, and as a beam pipe most other elements.
They all follow the same convention.
A half-aperture of zero or less removes the boundary in that plane, while the other plane still
cuts.
Bounding a single plane gives a jaw (slit) collimator: with only ``aperture_y`` set, a particle is
lost when ``|y| > aperture_y`` at any ``x``, and the ``rectangular`` and ``elliptical`` shapes
degenerate to the same slab.
Bounding both planes gives an iris of the element's shape: an ellipse for the beam pipe, and a
rectangle or an ellipse for the ``Aperture`` collimator, depending on its ``shape``.
The aperture is disabled entirely only if both planes are zero or less, which is the default.

.. py:class:: impactx.elements.CFbend(*, ds, rc, k, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   A combined function bending magnet.  This is an ideal Sbend with a normal quadrupole field component.

   :param ds: Segment length in m.
   :param rc: Radius of curvature in m.
   :param k:  Quadrupole strength in m^(-2) (MADX convention)
              = (gradient in T/m) / (rigidity in T-m)
              k > 0 horizontal focusing
              k < 0 horizontal defocusing
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.ConstF(*, ds, kx, ky, kt, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   A linear Constant Focusing element.

   :param ds: Segment length in m.
   :param kx: Focusing strength for x in 1/m.
   :param ky: Focusing strength for y in 1/m.
   :param kt: Focusing strength for t in 1/m.
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

   .. py:property:: kx

      focusing x strength in 1/m

   .. py:property:: ky

      focusing y strength in 1/m

   .. py:property:: kt

      focusing t strength in 1/m

.. py:class:: impactx.elements.DetuningImpedance(*, plane, circumference, frequency, real, imag, num_harmonics=64, name=None)

   The detuning (quadrupolar) impedance of a ring in one plane, concentrated at one position.
   See :ref:`Impedances of Rings <theory-ring-impedances>` for the model and its sign convention.

   In a vacuum chamber that is not round, the current of the beam deflects each particle in proportion to its own position.
   This shifts the tunes of the particles, and the shift changes along a bunch.
   Combine this element with :py:class:`~impactx.elements.TransverseImpedance` for the wakefields of the oscillations of the beam.

   .. code-block:: python

      from impactx import elements, impedance

      # copper chamber with a full height of 8 cm
      f = np.linspace(0.1e6, 200.0e6, 2001)
      Z = impedance.transverse_resistive_wall(f, length=100.0, radius=0.04, conductivity=5.8e7)
      Z = impedance.parallel_plates(Z)
      elements.TransverseImpedance(
          plane="y", circumference=248.0, tune=6.2, beta=9.0, **impedance.table(f, Z["dipole_y"])
      )
      elements.DetuningImpedance(
          plane="y", circumference=248.0, **impedance.table(f, Z["detuning_y"])
      )

   :param plane: plane of the deflection: ``"x"`` or ``"y"``
   :param circumference: circumference of the ring in m
   :param frequency: frequencies of the impedance in Hz, not negative and increasing.
      The impedance is interpolated linearly, constant below the first frequency, and zero above the last frequency.
      The value at zero frequency acts for the average current.
   :param real: real part of the impedance in Ohm/m at these frequencies
   :param imag: imaginary part of the impedance in Ohm/m at these frequencies, which is negative for a defocusing impedance at low frequencies
   :param num_harmonics: number of harmonics of the revolution frequency
   :param name: an optional name for the element

   .. py:method:: set_impedance(frequency, real, imag)

      Replace the impedance, e.g., in a hook if the impedance depends on the energy of the beam.

.. py:class:: impactx.elements.DipEdge(*, psi, rc, g, R=1, K0=pi**2/6, K1=0, K2=1, K3=1/6, K4=0, K5=0, K6=0, model="linear", location="entry", modify_ref_part=False, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   Edge focusing associated with bend entry or exit

   If ``model = "linear_slac75"``, then the model is given by the linear part of the map described in:

   * K. L. Brown, SLAC Report No. 75 (1982)

   which coincides with the dipole edge focusing model in MAD-X.

   If ``model = "nonlinear_hwang_lee"``, then the model is given by:

   * K. Hwang and S. Y. Lee, PRAB 18, 122401 (2015).

   as represented in the explicit, symplectic form provided in:

   * C. Mitchell and K. Hwang, in Proc. NAPAC2025, TUP040, Sacramento, CA (2025).

   Here, ``g`` denotes the magnetic gap, which is a length scale that sets the rate of decay of the fringe field.  The values ``K0`` - ``K6`` denote
   dimensionless field integrals, describing the shape of the fringe field, as defined in eqs. (28-34) of Hwang & Lee PRAB 18.  In
   particular, ``K2`` is the well-known fringe field parameter denoted ``FINT`` in MAD-X.  The default values of the field integrals ``K0`` - ``K6`` are
   those given in Hwang & Lee PRAB 18, eq. (52), corresponding to a ``tanh`` (i.e. logistic) field profile.

   If ``model = "linear_hwang_lee"``, then the model is given by the linearization of this map.  In this case, the values ``K0=K1=K5=0`` are assumed.  This enforces zero centroid offset and ensures the correct bend angle.
   This is identical to the linear model in K. L. Brown when expanded to first order in ``g/rc`` (gap / radius of curvature).

   Note that the MAD-X DIPEDGE element uses as input the half-gap ``HGAP = g/2``, and sets the default value ``FINT = 0`` (while
   the corresponding default value of ``K2`` is set to 1).

   Note that the nonlinear model includes a nonzero horizontal translation (depending on the field integral values) that is present even for a particle that begins on the ideal "hard-edge" reference
   trajectory.  For a beam, this will result in a centroid offset that will produce centroid oscillations in the downstream beamline. In practice, this can be avoided by aligning the downstream elements with
   the true horizontal position (after including the effect of the fringe field).  To model this correction, we allow two options in the dipedge model:

   * the option ``modify_ref_part = False`` (default), in which the shift due to the fringe field is applied to each beam particle phase space vector but not to the reference particle phase space vector --
   this model makes sense if the shift due to the fringe field is not considered in the baseline design, so that downstream elements are aligned with the "idealized" reference trajectory

   * the option ``modify_ref_part = True``, in which the shift due to the fringe field is applied to the reference particle phase space vector, but not to the beam particle phase space vector --
   this model makes sense if the shift due to the fringe field is considered as part of the baseline design, so that downstream elements are aligned with the "shifted" reference trajectory

   :param psi: Pole face angle [radians]
   :param rc: Radius of curvature [m]
   :param g: Gap parameter [m]
   :param R: Length scale used in fringe field integrals [m]
   :param K0: Fringe field integral [unitless]
   :param K1: Fringe field integral [unitless]
   :param K2: Fringe field integral [unitless]
   :param K3: Fringe field integral [unitless]
   :param K4: Fringe field integral [unitless]
   :param K5: Fringe field integral [unitless]
   :param K6: Fringe field integral [unitless]
   :param model: the fringe field model: ``linear_slac75`` (default), ``nonlinear_hwang_lee``, or ``linear_hwang_lee``
   :param location: the fringe field edge location: ``entry`` (default) or ``exit``
   :param modify_ref_part: apply fringe field to the reference particle ``True`` or ``False`` (default)
   :param dx: horizontal translation error [m]
   :param dy: vertical translation error [m]
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

.. py:class:: impactx.elements.Drift(*, ds, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   A drift.

   :param ds: Segment length in m
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.ChrDrift(*, ds, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   A drift with chromatic effects included.  The Hamiltonian is expanded
   through second order in the transverse variables (x,px,y,py), with the exact pt
   dependence retained.

   :param ds: Segment length in m
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.ExactDrift(*, ds, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   A drift using the exact nonlinear transfer map.

   :param ds: Segment length in m
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.ElectronCloud(*, length, density, pipe_aperture_x, pipe_aperture_y, pipe_shape="elliptical", cloud_size_x=None, cloud_size_y=None, num_cells=64, num_steps=1000, num_electrons=20000, circumference=None, wall="absorbing", peak_yield=None, wall_source=0, gas_source=0, magnetic_field=[0, 0, 0], beam_smoothing=0, name=None)

   An electron cloud in a beam pipe, which acts on the beam at one position.
   See :ref:`Electron Clouds <theory-electron-cloud>` for the model and its limitations.

   The beam passes the electrons one slice after another, and the electrons move in the transverse fields of the beam and of the electrons.
   Then the electrons deflect the beam.
   By default, every passage starts with a new cloud of electrons at rest.
   With a ``circumference``, the electrons stay in the beam pipe, and the element simulates the build-up of the cloud over many turns.

   Particles outside of the beam pipe do not interact with the electrons, but are not lost.
   To remove them, use an element with an aperture.

   .. code-block:: python

      from impactx import elements

      cloud = elements.ElectronCloud(
          length=248.0, density=8.0e11, pipe_aperture_x=0.11, pipe_aperture_y=0.11
      )

      # build-up from electrons of lost beam particles in a solenoid
      build_up = elements.ElectronCloud(
          length=1.0,
          density=0.0,
          pipe_aperture_x=0.11,
          pipe_aperture_y=0.11,
          circumference=248.0,
          wall="titanium_nitride",
          wall_source=4.4e-7,
          magnetic_field=[0.0, 0.0, 3.0e-3],
          beam_smoothing=1.5,
          num_steps=4000,
      )

   :param length: length of the cloud along the beam pipe in m.
      The electrons act at the position of this element: for a cloud over a long part of the lattice, use several elements with a part of the length, or one with an effective length.
   :param density: density of the electrons in :math:`1/\mathrm{m}^3` in a new cloud
   :param pipe_aperture_x: horizontal half aperture of the beam pipe in m
   :param pipe_aperture_y: vertical half aperture of the beam pipe in m
   :param pipe_shape: cross section of the beam pipe: ``"elliptical"`` or ``"rectangular"``
   :param cloud_size_x: horizontal half size in m of a new cloud, which has the shape of the pipe.
      By default, the cloud fills the pipe.
   :param cloud_size_y: vertical half size in m of a new cloud
   :param num_cells: number of cells over the beam pipe in x, and in y: an even number
   :param num_steps: number of time steps from the first to the last particle of the beam, or over the ``circumference``
   :param num_electrons: number of macro-electrons, an even number.
      With new electrons from the wall or from the gas, there can be up to twice as many.
   :param circumference: distance of two passages of the beam in m, between which the electrons stay in the beam pipe.
      By default, every passage starts with a new cloud.
   :param wall: surface of the wall for the emission of secondary electrons: ``"absorbing"`` (no secondary electrons), ``"copper"``, ``"stainless_steel"``, or ``"titanium_nitride"``
   :param peak_yield: maximum number of secondary electrons per electron that hits the wall, for normal incidence.
      By default, this is the value of the surface, about 2.
   :param wall_source: number of electrons from the wall for each beam particle and meter of the beam pipe, e.g., from lost beam particles
   :param gas_source: number of electrons from the residual gas for each beam particle and meter of the beam pipe
   :param magnetic_field: uniform magnetic field (x, y, z) in T, which acts on the electrons
   :param beam_smoothing: rms length in m of an average of the beam over the coordinate :math:`t`, for the field that acts on the electrons.
      This reduces the noise from the number of macro-particles in the beam, which would increase the number of secondary electrons.
   :param name: an optional name for the element

   .. py:property:: history

      Dictionary of arrays with one value for each time step in the last passage of a beam:

      * ``t``: coordinate :math:`t` in m of the particles that pass at this time
      * ``beam_line_density``: beam particles per m
      * ``beam_mean_x``, ``beam_mean_y``: center of the beam in m
      * ``line_density``: electrons per m that have not hit the wall
      * ``mean_x``, ``mean_y``: center of the electrons in m
      * ``center_density``: density of the electrons in the beam in :math:`1/\mathrm{m}^3`, i.e., in an ellipse with the half sizes :math:`2 \sigma_x` and :math:`2 \sigma_y`
      * ``wall_electrons``: electrons per m that hit the wall in the last time step
      * ``wall_energy``: energy in J/m that stays in the wall from these electrons

      The arrays are empty before the first passage.

   .. py:property:: electrons

      Dictionary of arrays with the macro-electrons on this MPI rank at the end of the last passage, or ``None`` before the first passage:

      * ``x``, ``y``: position in m
      * ``ux``, ``uy``, ``uz``: velocity in units of the speed of light
      * ``w``: number of electrons per m of the beam pipe

      With a ``circumference``, the next passage starts with these electrons.
      Set this to ``None`` to start with a new cloud, or to other electrons, e.g., from an earlier simulation.

   .. py:method:: secondary_yield(energy, angle=0)

      Mean number of secondary electrons per electron that hits the wall.

      :param energy: kinetic energy of the electron in eV, or an array
      :param angle: angle between its direction and the normal of the wall in rad, or an array

.. py:class:: impactx.elements.Kicker(*, xkick, ykick, unit="dimensionless", dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   A thin transverse kicker.

   :param xkick: horizontal kick strength (dimensionless OR T-m)
   :param ykick: vertical kick strength (dimensionless OR T-m)
   :param unit: specification of units (``"dimensionless"`` in units of the magnetic rigidity of the reference particle or ``"T-m"``)
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

.. py:class:: impactx.elements.LinearMap(*, R, ds=0, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   A custom, linear transport matrix.

   The matrix elements :math:`R(i,j)` are indexed beginning with 1, so that :math:`i,j=1,2,3,4,5,6`.

   The matrix :math:`R` multiplies the phase space vector :math:`(x,px,y,py,t,pt)`, where coordinates :math:`(x,y,t)` have units of m
   and momenta :math:`(px,py,pt)` are dimensionless.  So, for example, :math:`R(1,1)` is dimensionless, and :math:`R(1,2)` has units of m.

   The internal tracking methods used by ImpactX are symplectic.  However, if a user-defined linear map :math:`R` is provided, it is
   up to the user to ensure that the matrix :math:`R` is symplectic.  Otherwise, this condition may be violated.

   :param R: a linear transport map to multiply with the phase space vector :math:`(x,px,y,py,t,pt)`.
   :param ds: length associated with a user-defined linear element (defaults to 0), in m
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

   .. note::

      This element cannot be sliced, so a collective effect kick (space charge,
      CSR, ISR) is applied as ``K(ds/2) M(ds) K(ds/2)``: half a kick, the element
      map, then the other half, at two collective solves per element
      (see :py:attr:`~impactx.ImpactX.strang_split`).
      Model it as several shorter elements to resolve collective effects along
      its length.

.. py:class:: impactx.elements.Multipole(*, multipole, K_normal, K_skew, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   A general thin multipole element.

   :param multipole: index m (m=1 dipole, m=2 quadrupole, m=3 sextupole etc., up to m=13)
   :param K_normal: Integrated normal multipole coefficient (meter^(-m+1))
                    = ds * 1/(magnetic rigidity in T-m) * (derivative of order :math:`m-1` of :math:`B_y` with respect to :math:`x`)
   :param K_skew: Integrated skew multipole coefficient (meter^(-m+1))
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

.. py:class:: impactx.elements.ExactCFbend(*, ds, k_normal, k_skew, unit=0, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, int_order=2, mapsteps=10, nslice=1, name=None)

   A thick combined-function dipole magnet using the exact relativistic Hamiltonian, including all kinematic nonlinearities.
   The user must provide arrays containing normal and skew multipole coefficients, which can be specified up to decapole order (m=5).
   The multipole coefficients are defined in the curvilinear coordinate system defined by the nominal reference trajectory.
   For definitions of the coordinate system and (curvilinear) multipole coefficients we follow:

   T. Zolkin, Phys. Rev. Accel. Beams 20, 043501 (2017), `DOI:10.1103/PhysRevAccelBeams.20.043501 <https://link.aps.org/doi/10.1103/PhysRevAccelBeams.20.043501>`__

   The coefficients must appear in the following sequence:

   dipole, quadrupole, sextupole, octupole, etc...

   Particle tracking is performed using symplectic integration based on the Hamiltonian splitting :math:`H = H_1 + H_2`.
   Here :math:`H_1` is the exact nonlinear Hamiltonian for a sector bend (including the kinematic square root),
   and :math:`H_2` is the term containing the vector potential, which is a superposition of multipole contributions.

   The vector potential is obtained from Table XI of the above-cited reference.

   :param ds: Segment length in m.
   :param k_normal: Array of normal multipole coefficients (in meter^(-m) OR in T/meter^(m-1) for m=1,2,3,..)
   :param k_skew: Array of skew multipole coefficients (in meter^(-m) OR in T/meter^(m-1) for m=1,2,3,...)
   :param unit: specification of units for multipole coefficients (by default, these are normalized by magnetic rigidity)
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param int_order: the order used for symplectic integration (2, 4, or 6)
   :param mapsteps: number of integration steps per slice used for symplectic integration
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

   The arrays k_normal and k_skew must have the same number of elements.

   .. py:property:: unit

      unit specification for multipole coefficients

   .. py:property:: int_order

      the order used for symplectic integration (2, 4, or 6)

   .. py:property:: mapsteps

      number of integration steps per slice used for symplectic integration


.. py:class:: impactx.elements.ExactMultipole(*, ds, k_normal, k_skew, unit=0, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, int_order=2, mapsteps=10, nslice=1, name=None)

   A thick Multipole magnet using the exact relativistic Hamiltonian, including all kinematic nonlinearities.
   The user must provide arrays containing normal and skew multipole coefficients, which can be specified up to order m=12.
   The fields are assumed to be uniform along the longitudinal beamline coordinate (hard-edge model).
   The coefficients must appear in the following sequence:

   dipole, quadrupole, sextupole, octupole, etc...

   (Note: A nonzero dipole normal or skew coefficient results in a kick to the beam particles, but the reference particle is not deflected.)

   Particle tracking is performed using symplectic integration based on the Hamiltonian splitting H = H_1 + H_2.
   Here H_1 is the nonlinear Hamiltonian for a drift (including the kinematic square root),
   and H_2 is the term containing the vector potential, which is a superposition of multipole contributions.

   :param ds: Segment length in m.
   :param k_normal: Array of normal multipole coefficients (in meter^(-m) OR in T/meter^(m-1) for m=1,2,3,..)
   :param k_skew: Array of skew multipole coefficients (in meter^(-m) OR in T/meter^(m-1) for m=1,2,3,...)
   :param unit: specification of units for multipole coefficients (by default, these are normalized by magnetic rigidity)
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param int_order: the order used for symplectic integration (2, 4, or 6)
   :param mapsteps: number of integration steps per slice used for symplectic integration
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

   .. py:property:: unit

      unit specification for multipole coefficients

   .. py:property:: int_order

      the order used for symplectic integration (2, 4, or 6)

   .. py:property:: mapsteps

      number of integration steps per slice used for symplectic integration

.. py:class:: impactx.elements.Empty

   This element does nothing.

.. py:class:: impactx.elements.NonlinearLens(*, knll, cnll, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   Single short segment of the nonlinear magnetic insert element.

   A thin lens associated with a single short segment of the
   nonlinear magnetic insert described by V. Danilov and
   S. Nagaitsev, PRSTAB 13, 084002 (2010), Sect. V.A.  This
   element appears in MAD-X as type ``NLLENS``.

   :param knll: integrated strength of the nonlinear lens (m)
   :param cnll: distance of singularities from the origin (m)
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

.. py:class:: impactx.elements.BeamMonitor(name, *, backend="default", encoding="g", period_sample_intervals=1, particles=True, beam_moments=True)

   A beam monitor, writing all beam particles at fixed ``s`` to openPMD files.

   If the same element ``name`` is used multiple times, then an output series is created with multiple outputs.

   The `I/O backend <https://openpmd-api.readthedocs.io/en/latest/backends/overview.html>`_ for `openPMD <https://www.openPMD.org>`_ data dumps.
   ``bp4``/``bp5`` is the `ADIOS2 I/O library <https://csmd.ornl.gov/adios>`_, ``h5`` is the `HDF5 format <https://www.hdfgroup.org/solutions/hdf5/>`_, and ``json`` is a `simple text format <https://en.wikipedia.org/wiki/JSON>`_.
   ``json`` only works with serial/single-rank jobs.
   By default, the first available backend in the order given above is taken.

   openPMD `iteration encoding <https://openpmd-api.readthedocs.io/en/latest/usage/concepts.html#iteration-and-series>`__ determines if multiple files are created for individual output steps or not.
   Variable based is an `experimental feature with ADIOS2 <https://openpmd-api.readthedocs.io/en/0.14.0/backends/adios2.html#experimental-new-adios2-schema>`__ and currently requires linear read access (``Access.read_linear``) in downstream readers.

   :param name: name of the series
   :param backend: I/O backend, e.g., ``bp``, ``h5``, ``json``
   :param encoding: openPMD iteration encoding: (v)ariable based, (f)ile based, (g)roup based (default)
   :param period_sample_intervals: for periodic lattice, only output every Nth period (turn)
   :param particles: output the individual particles of the beam (default: ``True``)
   :param beam_moments: output the beam moments (reduced beam characteristics) as openPMD attributes (default: ``True``)

   .. py:property:: name

      name of the series

   .. py:property:: particles

      Output the individual particles of the beam (default: ``True``).
      When set to ``False``, the beam monitor becomes a fast, small diagnostic that stores only per-output attributes (reference particle and, if enabled, beam moments).

   .. py:property:: beam_moments

      Output the beam moments (reduced beam characteristics) of the whole bunch as openPMD attributes on the ``beam`` particle species (default: ``True``).

   .. py:property:: nonlinear_lens_invariants

      Compute and output the invariants H and I within the nonlinear magnetic insert element.
      Requires ``particles=True``.

   .. py:property:: alpha

      Twiss alpha of the bare linear lattice at the location of output for the nonlinear IOTA invariants H and I.
      Horizontal and vertical values must be equal.

   .. py:property:: beta

      Twiss beta (in meters) of the bare linear lattice at the location of output for the nonlinear IOTA invariants H and I.
      Horizontal and vertical values must be equal.

   .. py:property:: tn

      Dimensionless strength of the IOTA nonlinear magnetic insert element used for computing H and I.

   .. py:property:: cn

      Scale factor (in meters^(1/2)) of the IOTA nonlinear magnetic insert element used for computing H and I.

.. py:class:: impactx.elements.Source(distribution, openpmd_path, *, active_once=True, load_ref_particle=True, load_step=None, load_step_index=None, name=None)

   A particle source.
   Currently, this only supports openPMD files from our :py:class:`impactx.elements.BeamMonitor`

   :param distribution: Distribution type of particles in the source. currently, only ``"openPMD"`` is supported
   :param openpmd_path: path to the openPMD series
   :param active_once: Inject particles only for the first lattice period. Default: ``True``
   :param load_ref_particle: Restore the reference particle from the species metadata of the openPMD file. Default: ``True``
   :param load_step: Which step (iteration) to load from the openPMD series, selected by step number. Default: ``None``
   :param load_step_index: Which step (iteration) to load from the openPMD series, selected by position in the file. Default: ``None``
   :param name: an optional name for the element

   .. note::

      ``load_step`` is the ImpactX step at which the :py:class:`impactx.elements.BeamMonitor`
      wrote the beam, which is stored as the openPMD iteration in the file.
      These step numbers are usually not consecutive, because the global step counter also advances in
      the elements between two monitors: list them with, e.g., `openpmd-ls <https://openpmd-api.readthedocs.io/en/0.17.1/utilities/cli.html>`__ before selecting one.
      A step that is not in the file is an error, which lists the steps that are in it.
      A negative value is an error, too: the step numbers in a file are not negative, use
      ``load_step_index`` to count back from the last step.

      ``load_step_index`` selects the step by position in the file instead: ``0`` is the first step
      and ``-1`` is the last, counting back from it as in Python, e.g. ``load_step_index=-2`` is the
      second to last step.
      Use this when the step numbers in the file are not known, e.g. ``load_step_index=-2`` to
      continue from the turn before the last one that a ring wrote.
      An index that reaches past either end of the file is an error, which lists the steps in it.

      Set at most one of ``load_step`` and ``load_step_index``.
      If neither is set, the last step in the file is loaded.

   .. note::

      With ``load_ref_particle``, the reference particle state (:math:`s`, positions, momenta, mass, charge
      and the gyromagnetic anomaly) is restored exactly from the iteration the particles are read from.
      Set ``load_ref_particle=False`` to load all particles relative to a manually configured reference
      particle: the relative particle coordinates in the file (in particular the momenta :math:`p_x`,
      :math:`p_y` and :math:`p_t`, which are normalized by the reference particle momentum) are then
      interpreted with respect to the existing reference particle.
      The existing reference particle in that case needs to be manually configured before the tracking loop.
      This option acts when particles are tracked or pushed (:py:func:`impactx.push`),
      it has no effect in envelope or reference-particle-only tracking.

   .. attention::

      In MPI-parallel simulations, reading the particles in the source file is distributed over all MPI ranks:
      each of the :math:`N` ranks reads a different contiguous chunk of :math:`1/N`-th of the particles, independent of their position.
      This balances the I/O and memory load between the ranks.

      When ImpactX needs to sort particles spatially, it will redistribute them over MPI ranks automatically during tracking.

.. py:class:: impactx.elements.Programmable(*, ds=0.0, includes_collective_effects=False, nslice=1, name=None)

   A programmable beam optics element.

   This element can be programmed to receive callback hooks into Python functions.
   See :ref:`usage-howto-python-extend` for a worked example.

   :param ds: Segment length in m.
   :param includes_collective_effects: the push hooks already model collective effects over the length of this element, see :py:attr:`includes_collective_effects`
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

   .. note::

      The Strang split (:py:attr:`~impactx.ImpactX.strang_split`) cannot halve this element's
      push, so it halves the collective effect kick (space charge, CSR, ISR)
      instead: ``K(ds/2) M(ds) K(ds/2)`` per slice, at two collective solves per
      slice.

   .. py:property:: includes_collective_effects

      Declares that the push hooks already model collective effects over the length of this
      element, e.g., because they call an external code that computes the beam self-fields or
      plasma wakefields.
      If ``True``, ImpactX applies no additional collective effect kicks (space charge,
      wakefields, CSR, ISR) for this element, so these effects are not applied twice.
      If ``False`` (default), ImpactX applies the enabled collective effects to this element
      like to any other element of finite length.

   .. note::

      The ``Programmable`` element is intended for *replacing* a beamline element's
      particle push with custom Python code (e.g. a non-linear kick, tabulated map,
      or ML surrogate). The ``beam_particles`` callback is invoked per particle
      tile for performance, so the beam is presented in chunks, not as a single
      global container, which is a poor fit for observation/analysis.

      For **in-situ analysis** of the beam, prefer a :py:attr:`~impactx.ImpactX.hook`
      callback instead: ``sim.beam`` and methods like
      :py:meth:`~impactx.ParticleContainer.to_df` give you the full beam in one place.
      See :ref:`usage-howto-python-particle-data`.

   .. py:property:: push

      This is a function hook for pushing the whole particle container.
      Either this function is implemented or ``beam_particles`` and ``ref_particle`` are needed.
      This accepts a function or lambda with the following arguments:

      .. py:method:: user_defined_function(pc: impactx.ParticleContainer, step: int)

         This function is called for the particle container as it passes through the element.
         Note that the reference particle must be updated *before* the beam particles are pushed.

   .. py:property:: beam_particles

      This is a function hook for pushing all beam particles.
      This accepts a function or lambda with the following arguments:

      .. py:method:: user_defined_beam_function(pti: impactx.ImpactXParIter, refpart: impactx.RefPart)

         This function is called repeatedly for all particle tiles or boxes in the beam particle container.
         Particles can be pushed and are relative to the reference particle

   .. py:property:: ref_particle

      This is a function hook for pushing the reference particle.
      This accepts a function or lambda with the following argument:

      .. py:method:: user_defined_refpart_function(refpart: impactx.RefPart)

         This function is called for the reference particle as it passes through the element.
         The reference particle is updated *before* the beam particles are pushed.

.. py:class:: impactx.elements.Quad(*, ds, k, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   A Quadrupole magnet.

   :param ds: Segment length in m.
   :param k:  Quadrupole strength in m^(-2) (MADX convention)
              = (gradient in T/m) / (rigidity in T-m)
              k > 0 horizontal focusing
              k < 0 horizontal defocusing
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.ChrQuad(*, ds, k, unit=0, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   A Quadrupole magnet, with chromatic effects included.  The Hamiltonian is expanded
   through second order in the transverse variables (x,px,y,py), with the exact pt
   dependence retained.

   :param ds: Segment length in m.
   :param k:  Quadrupole strength in m^(-2) (MADX convention, if unit = 0)
              = (gradient in T/m) / (rigidity in T-m)
          OR  Quadrupole strength in T/m (MaryLie convention, if unit = 1)
              k > 0 horizontal focusing
              k < 0 horizontal defocusing
   :param unit: specification of units for quadrupole field strength
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

   .. py:property:: k

      quadrupole strength in 1/m^2 (or T/m)

   .. py:property:: unit

      unit specification for quad strength

.. py:class:: impactx.elements.ExactQuad(*, ds, k, unit=0, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, int_order=2, mapsteps=10, nslice=1, name=None)

   A Quadrupole magnet using the exact relativistic Hamiltonian, including all kinematic nonlinearities.
   Particle tracking is performed using symplectic integration based on the Hamiltonian splitting H = H_1 + H_2.
   Here H_1 is the Hamiltonian for a linear quadrupole (containing all terms quadratic in the phase space variables),
   and H_2 is the remainder (including the kinematic square root).  This suggested splitting appears for example in:

   D. L. Bruhwiler et al, in Proc. of EPAC 98, pp. 1171-1173 (1998).
   E. Forest, J. Phys. A: Math. Gen. 39, 5321 (2006).

   :param ds: Segment length in m.
   :param k:  Quadrupole strength in m^(-2) (MADX convention, if unit = 0)
              = (gradient in T/m) / (rigidity in T-m)
          OR  Quadrupole strength in T/m (MaryLie convention, if unit = 1)
              k > 0 horizontal focusing
              k < 0 horizontal defocusing
   :param unit: specification of units for quadrupole field strength
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param int_order: the order used for symplectic integration (2, 4, or 6)
   :param mapsteps: number of integration steps per slice used for symplectic integration
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

   .. py:property:: k

      quadrupole strength in 1/m^2 (or T/m)

   .. py:property:: unit

      unit specification for quad strength

   .. py:property:: int_order

      the order used for symplectic integration (2, 4, or 6)

   .. py:property:: mapsteps

      number of integration steps per slice used for symplectic integration

.. py:class:: impactx.elements.QuadEdge(*, k, unit=0, flag="entry", dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   Hard-edge nonlinear fringe field map for a Quadrupole.  This is a nonlinear symplectic map (derived from a third-order Lie generator), representing
   the effect of quadrupole entry or exit fringe fields in the hard-edge limit. This is an explicit symplectification of the Lie map that appears in eq
   (28) of:  E. Forest and J. Milutinovic, Nucl. Instrum. and Methods in Phys. Res. A 269, 474-482 (1988).

   :param k:  Quadrupole strength in m^(-2) (MADX convention, if unit = 0)
              = (gradient in T/m) / (rigidity in T-m)
          OR  Quadrupole strength in T/m (MaryLie convention, if unit = 1)
              k > 0 horizontal focusing
              k < 0 horizontal defocusing
   :param unit: specification of units for quadrupole field strength
   :param flag: location of edge (``"entry"`` or ``"exit"``)
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

.. py:class:: impactx.elements.ChrPlasmaLens(*, ds, k, unit=0, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   An active cylindrically symmetric plasma lens, with chromatic effects included.
   The Hamiltonian is expanded through second order in the transverse variables
   (x,px,y,py), with the exact pt dependence retained.

   :param ds: Segment length in m.
   :param k:  focusing strength in m^(-2) (if unit = 0)
              = (azimuthal magnetic field gradient in T/m) / (rigidity in T-m)
              OR  azimuthal magnetic field gradient in T/m (if unit = 1)
   :param unit: specification of units for plasma lens focusing strength
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

   .. py:property:: k

      plasma lens focusing strength in 1/m^2 (or T/m)

   .. py:property:: unit

      unit specification for plasma lens focusing strength

.. py:class:: impactx.elements.ChrAcc(*, ds, ez, bz, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   Acceleration in a uniform field Ez, with a uniform solenoidal field Bz.

   The Hamiltonian is expanded through second order in the
   transverse variables (x,px,y,py), with the exact pt dependence retained.

   :param ds: Segment length in m
   :param ez: electric field strength in m^(-1)
              = (charge * electric field Ez in V/m) / (m*c^2)
   :param bz: magnetic field strength in m^(-1)
              = (charge * magnetic field Bz in T) / (m*c)
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

   .. py:property:: ez

      electric field strength in 1/m

   .. py:property:: bz

      magnetic field strength in 1/m

.. py:class:: impactx.elements.RFCavity(*, ds, escale, freq, phase, cos_coefficients=None, sin_coefficients=None, z=None, field_on_axis=None, ncoef=None, z_data=None, wake_x_data=None, wake_y_data=None, wake_z_data=None, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, mapsteps=10, nslice=1, name=None)

   A radiofrequency cavity.  See :ref:`Models of Soft-Edge Elements <theory-softedge-elements>`.

   Provide **either** pre-computed Fourier coefficients (``cos_coefficients``, ``sin_coefficients``)
   **or** raw on-axis field data (``z``, ``field_on_axis``, ``ncoef``), not both.
   When the latter is given, Fourier coefficients are computed automatically
   using :func:`impactx.fourier_coefficients`.

   The units used for the on-axis longitudinal electric field are described in the documentation of ``escale`` below.  For example, if the values used to
   describe the on-axis electric field (as specified in ``cos_coefficients``, ``sin_coefficients``, or ``gradient_on_axis``) attain a peak on-axis value of 1, then the parameter
   ``escale``, which multiplies this profile, specifies the peak value of the longitudinal electric field gradient on-axis, divided by particle rest energy.

   In this case, ``escale`` has units of inverse meters.

   :param ds: Segment length in m.
   :param escale: scaling factor for on-axis RF electric field in 1/m
                  = (peak on-axis electric field Ez in MV/m) / (particle rest energy in MeV)
   :param freq: RF frequency in Hz
   :param phase: RF driven phase in degrees
   :param cos_coefficients: array of ``float`` cosine coefficients in Fourier expansion of on-axis electric field Ez (optional); default is a 9-cell TESLA superconducting cavity model from `DOI:10.1103/PhysRevSTAB.3.092001 <https://doi.org/10.1103/PhysRevSTAB.3.092001>`__
   :param sin_coefficients: array of ``float`` sine coefficients in Fourier expansion of on-axis electric field Ez (optional); default is a 9-cell TESLA superconducting cavity model from `DOI:10.1103/PhysRevSTAB.3.092001 <https://doi.org/10.1103/PhysRevSTAB.3.092001>`__
   :param z: array of longitudinal positions in m, covering the element from entry (``min(z)``) to exit (``max(z)``); the range is scaled to ``ds`` (alternative to Fourier coefficients)
   :param field_on_axis: array of on-axis electric field Ez values, typically normalized to a peak absolute value of 1; multiplied by ``escale`` (alternative to Fourier coefficients)
   :param ncoef: number of Fourier coefficients to compute (alternative to Fourier coefficients)
   :param z_data: optional longitudinal positions of the single-particle wake function in m, ascending from 0 in uniform steps; other positions are not yet implemented and raise a ``RuntimeError``; the wake function is zero beyond the last position
   :param wake_x_data: optional horizontal single-particle wake function data; not yet implemented, anything but ``None`` or an empty array raises a ``RuntimeError``
   :param wake_y_data: optional vertical single-particle wake function data; not yet implemented, anything but ``None`` or an empty array raises a ``RuntimeError``
   :param wake_z_data: optional longitudinal single-particle wake function data in V/(C m), positive where it decelerates a trailing particle
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param mapsteps: number of integration steps per slice used for map and reference particle push in applied fields
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.Sbend(*, ds, rc, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   An ideal sector bend.

   :param ds: Segment length in m.
   :param rc: Radius of curvature in m.
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.ExactSbend(*, ds, phi, B=0.0, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   An ideal sector bend using the exact nonlinear map.  The model consists of a uniform bending field B_y with a hard edge.  Pole faces are
   normal to the entry and exit velocity of the reference particle.

   References:

   * D. L. Bruhwiler et al, in Proc. of EPAC 98, pp. 1171-1173 (1998).
   * E. Forest et al, Part. Accel. 45, pp. 65-94 (1994).

   :param ds: Segment length in m.
   :param phi: Bend angle in degrees.
   :param B: Magnetic field in Tesla; when B = 0 (default), the reference bending radius is defined by r0 = length / (angle in rad),   corresponding to a magnetic field of B = rigidity / r0; otherwise the reference bending radius is defined by r0 = rigidity / B.
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.Buncher(*, V, k, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   A short RF cavity element at zero crossing for bunching (MaryLie model).

   :param V: Normalized RF voltage drop V = Emax*L/(c*Brho)
   :param k: Wavenumber of RF in 1/m
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

.. py:class:: impactx.elements.ShortRF(*, V, freq, phase=-90.0, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   A short RF cavity element (MAD-X model).
   Particles that are decelerated to rest are lost.

   :param V: Normalized RF voltage V = maximum energy gain/(m*c^2)
   :param freq: RF frequency in Hz
   :param phase: RF synchronous phase in degrees (phase = 0 corresponds to maximum energy gain, phase = -90 corresponds go zero energy gain for bunching)
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

.. py:class:: impactx.elements.RFGap(*, V, freq, phase=-90.0, ttf_T=[1], ttf_S=[], driven=False, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   A thin accelerating gap of an RF cavity, e.g., in a drift tube linac.

   The energy gain in the gap depends on the velocity of a particle through the transit time factors :math:`T` and :math:`S`

   .. math::

      \Delta\gamma = V \, I_0(K r) \left[ T(\kappa) \cos\phi - S(\kappa) \sin\phi \right], \qquad
      \kappa = \frac{2 \pi f}{\beta c}, \qquad K = \frac{\kappa}{\gamma}

   where :math:`\phi` is the RF phase when the particle is in the center of the gap, and :math:`r` its radius.
   The transit time factors are the Fourier components of the on-axis field :math:`E_z(z)` that are even and odd around the center

   .. math::

      T(\kappa) = \frac{\int E_z \cos(\kappa z) \, dz}{\int E_z \, dz}, \qquad
      S(\kappa) = \frac{\int E_z \sin(\kappa z) \, dz}{\int E_z \, dz}.

   The map is symplectic. It includes the RF defocusing, and the changes of position and arrival time in the gap that follow from the dependence of the transit time factors on the energy.
   Particles that are decelerated to rest are lost.

   :param V: Normalized gap voltage :math:`V = q \int E_z \, dz / (m c^2)`
   :param freq: RF frequency in Hz
   :param phase: RF phase in the center of the gap in degrees (phase = 0 corresponds to maximum energy gain for ``ttf_S = []``).
      For ``driven=False``, this is the phase of the reference particle, for ``driven=True``, it is the phase at the time :math:`t=0`.
   :param ttf_T: coefficients of the polynomial :math:`T(\kappa) = \sum_i T_i \kappa^i` (up to 8), with :math:`\kappa` in 1/m
   :param ttf_S: coefficients of the polynomial :math:`S(\kappa) = \sum_i S_i \kappa^i` (up to 8), with :math:`\kappa` in 1/m
   :param driven: the RF phase follows the global time instead of the reference particle.
      Changes of the arrival time, e.g., from cavities upstream, then change the phase that the reference particle sees.
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

.. py:class:: impactx.elements.RFWaveform(*, V, waveform, circumference, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   A short RF cavity of a ring with a tabulated waveform, e.g., a barrier cavity or a cavity with feedforward.

   A particle gains the energy :math:`\Delta\gamma = V \, w(t)`.
   The values of the waveform :math:`w` are at equidistant times over one revolution period :math:`C / (\beta c)`, with linear interpolation in between, and repeat with this period.
   The first value is half a revolution period before the reference particle, which gains the energy in the center of the waveform.

   :param V: normalized voltage: energy gain/(m*c^2) for a value of one in the waveform
   :param waveform: values of the waveform, at least two. See :py:func:`impactx.programs.barrier_waveform`.
   :param circumference: circumference :math:`C` of the ring in m
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

.. py:class:: impactx.elements.OnAxisFieldMap(*, ds, ez=[], escale=1, freq=0, phase=0, bz=[], bscale=1, gradient=[], gscale=1, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, mapsteps=10, nslice=1, name=None)

   Superimposed fields of an RF cavity, a solenoid and quadrupoles, given by their profiles on the axis.

   The fields can overlap, e.g., for a solenoid around an RF cavity, or for the fringe fields of quadrupoles that extend into RF gaps or other quadrupoles.
   Off-axis fields follow from Maxwell's equations.
   Particles are tracked with symplectic steps of second order in the step size ``ds/nslice/mapsteps``.
   Particles that are decelerated to rest are lost.

   Every profile is a list of at least two values on a uniform grid from the entrance to the exit of the element.
   An empty list is a vanishing field.

   :param ds: Segment length in m
   :param ez: profile of the on-axis RF electric field
   :param escale: scaling factor for ``ez`` in 1/m
                  = (peak on-axis electric field Ez in MV/m) * charge / (particle rest energy in MeV)
   :param freq: RF frequency in Hz
   :param phase: RF driven phase in degrees: the RF field is proportional to :math:`\cos(2 \pi f t + \phi)`, with the global time :math:`t`
   :param bz: profile of the on-axis solenoid field
   :param bscale: scaling factor for ``bz`` in T
   :param gradient: profile of the quadrupole gradient :math:`\partial B_y / \partial x`
   :param gscale: scaling factor for ``gradient`` in T/m
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param mapsteps: number of integration steps per slice used for map and reference particle push in applied fields
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.FieldMap3D(*, ds, xmin, xmax, ymin, ymax, bx=None, by=None, bz=None, bscale=1, ex=None, ey=None, ez=None, cbx=None, cby=None, cbz=None, escale=1, freq=0, phase=0, follow_orbit=False, x_in=0, phi_in=0, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, int_order=2, mapsteps=10, nslice=1, name=None)

   A static magnetic field and an electric field on a uniform 3D grid, which can overlap.
   The electric field is static, or the one of an RF field for ``freq > 0``.
   See :ref:`theory-field-maps`.

   Particles are tracked with a symplectic integrator and without a paraxial approximation.
   The map is symplectic for any samples of the fields.
   Particle spin is supported.

   The samples are arrays with the shape ``(nx, ny, nz)``, with at least four samples in every direction.
   Components that are ``None`` vanish.
   The first and last sample in z are at the entrance and exit of the element, and the axis of the element is at :math:`x = y = 0`.
   Particles that leave the grid in x or y are lost.
   The functions in :ref:`usage-python-field-maps` read, complete and write field maps, and return the samples and the grid as keyword arguments of this element.

   A static electric field changes the energy of the reference particle by the voltage between the entrance and the exit on its orbit.
   Without a voltage, as in an einzel lens, the energy of every particle is the same in front of the field and behind it.
   Particles that are decelerated to rest are lost.

   The RF field for the global time :math:`t` is

   .. math::

      \mathbf{E}(x,y,z,t) = \mathbf{E}(x,y,z) \cos(2 \pi f t + \phi) , \qquad
      \mathbf{B}(x,y,z,t) = \mathbf{B}(x,y,z) \sin(2 \pi f t + \phi) , \qquad
      c \mathbf{B}(x,y,z) = - \frac{c}{2 \pi f} \nabla \times \mathbf{E}(x,y,z) .

   The sign of the magnetic field depends on this convention for the phase: check it for fields from other programs.
   Without ``cbx``, ``cby`` and ``cbz``, the magnetic field follows from derivatives of the samples of the electric field.
   This needs accurate samples: their errors are amplified by :math:`c / (2 \pi f h)` for the distance :math:`h` of the samples, which changes the focusing.
   Provide the magnetic field for fields from a numerical field solver.

   By default, the reference particle stays on the axis of the element, and only its energy and time change.
   This is for elements that do not deflect particles on the axis, such as quadrupoles, solenoids, RF cavities, and electrostatic lenses.
   With ``follow_orbit``, the reference particle follows its orbit in the horizontal plane :math:`y = 0`, as in dipole magnets.
   Then, the field must vanish at the entrance and exit of the element.

   .. note::

      At slices inside of the field, the momenta of the particles are canonical momenta.
      They are the same as the kinetic momenta where the longitudinal magnetic field and the transverse electric field vanish.
      In a static electric field, only ``pt`` is different: it includes the potential relative to the one on the axis.

   :param ds: length of the map in m
   :param xmin: position of the first samples in x in m
   :param xmax: position of the last samples in x in m
   :param ymin: position of the first samples in y in m
   :param ymax: position of the last samples in y in m
   :param bx: samples of the x component of the static magnetic field
   :param by: samples of the y component of the static magnetic field
   :param bz: samples of the z component of the static magnetic field
   :param bscale: scaling factor for the static magnetic field; the scaled field is in T
   :param ex: samples of the x component of the electric field
   :param ey: samples of the y component of the electric field
   :param ez: samples of the z component of the electric field
   :param cbx: samples of the x component of the RF magnetic field times the speed of light, in the unit of the electric field
   :param cby: samples of the y component of the RF magnetic field times the speed of light, in the unit of the electric field
   :param cbz: samples of the z component of the RF magnetic field times the speed of light, in the unit of the electric field
   :param escale: scaling factor for the electric field, and for the magnetic field of an RF field, in 1/m
                  = charge / (particle rest energy in MeV) for samples in MV/m
   :param freq: RF frequency in Hz, or zero for a static electric field
   :param phase: RF driven phase in degrees
   :param follow_orbit: does the reference particle follow its orbit in the field?
   :param x_in: with ``follow_orbit``, horizontal position of the reference particle in the map at the entrance in m
   :param phi_in: with ``follow_orbit``, horizontal angle of the reference particle to the axis of the map at the entrance in degrees
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param int_order: order of the symplectic integration in the step size (2 or 4)
   :param mapsteps: number of integration steps per slice; a step of fourth order consists of five steps of second order
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.SoftSolenoid(*, ds, bscale, cos_coefficients=None, sin_coefficients=None, z=None, field_on_axis=None, ncoef=None, unit=0, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, mapsteps=10, nslice=1, name=None)

   A soft-edge solenoid.  See :ref:`Models of Soft-Edge Elements <theory-softedge-elements>`.

   Provide **either** pre-computed Fourier coefficients (``cos_coefficients``, ``sin_coefficients``)
   **or** raw on-axis field data (``z``, ``field_on_axis``, ``ncoef``), not both.
   When the latter is given, Fourier coefficients are computed automatically
   using :func:`impactx.fourier_coefficients`.

   The units used for the on-axis longitudinal magnetic field data are determined by the parameter ``unit``.  For example, if the values used to
   describe the on-axis profile (as specified in ``cos_coefficients``, ``sin_coefficients``, or ``field_on_axis``) attain a peak on-axis value of 1, then the parameter
   ``bscale``, which multiplies this profile, specifies the peak value of the longitudinal magnetic field gradient on-axis.  If ``unit=0``, this is normalized by the magnetic rigidity.

   :param ds: Segment length in m.
   :param bscale: Scaling factor for on-axis magnetic field Bz in inverse meters (if unit = 0)
              = (magnetic field Bz in T) / (rigidity in T-m)
              OR  Magnetic field Bz in T (SI units, if unit = 1)
   :param cos_coefficients: array of ``float`` cosine coefficients in Fourier expansion of on-axis magnetic field Bz
            (optional); default is a thin-shell model from `DOI:10.1016/J.NIMA.2022.166706 <https://doi.org/10.1016/j.nima.2022.166706>`__
   :param sin_coefficients: array of ``float`` sine coefficients in Fourier expansion of on-axis magnetic field Bz
            (optional); default is a thin-shell model from `DOI:10.1016/J.NIMA.2022.166706 <https://doi.org/10.1016/j.nima.2022.166706>`__
   :param z: array of longitudinal positions in m, covering the element from entry (``min(z)``) to exit (``max(z)``); the range is scaled to ``ds`` (alternative to Fourier coefficients)
   :param field_on_axis: array of on-axis magnetic Bz field values, typically normalized to a peak absolute value of 1; multiplied by ``bscale`` (alternative to Fourier coefficients)
   :param ncoef: number of Fourier coefficients to compute (alternative to Fourier coefficients)
   :param unit: specification of units for scaling of the on-axis longitudinal magnetic field
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param mapsteps: number of integration steps per slice used for map and reference particle push in applied fields
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.Sol(*, ds, ks, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, nslice=1, name=None)

   An ideal hard-edge Solenoid magnet.

   :param ds: Segment length in m.
   :param ks: Solenoid strength in m^(-1) (MADX convention) in (magnetic field Bz in T) / (rigidity in T-m)
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.PRot(*, phi_in, phi_out, name=None)

   Exact map for a pole-face rotation in the x-z plane.

   :param phi_in: angle of the reference particle with respect to the longitudinal (z) axis in the original frame in degrees
   :param phi_out: angle of the reference particle with respect to the longitudinal (z) axis in the rotated frame in degrees
   :param name: an optional name for the element

.. py:class:: impactx.elements.PlaneXYRot(*, angle, dx=0, dy=0, rotation=0, name=None)

   Map for a transverse rotation in the x-y plane (i.e., about the reference velocity vector).

   :param angle: nominal angle of rotation in the x-y plane, in degrees
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param name: an optional name for the element

.. py:class:: impactx.elements.Aperture(*, aperture_x, aperture_y, repeat_x=0, repeat_y=0, shift_odd_x=False, shape="rectangular", action="transmit", dx=0, dy=0, rotation=0, name=None)

   A thin collimator element, applying a transverse aperture boundary.

   A half-aperture of zero or less disables the boundary in that plane, the same
   convention as every other element's ``aperture_x``/``aperture_y`` above.
   Note that with ``action="absorb"`` a disabled plane makes the absorbing domain
   unbounded in that direction, so disabling both planes absorbs the whole beam,
   while for ``action="transmit"`` the element has no effect on the beam.

   :param aperture_x: horizontal half-aperture (rectangular or elliptical) in m; zero or less disables the horizontal boundary
   :param aperture_y: vertical half-aperture (rectangular or elliptical) in m; zero or less disables the vertical boundary
   :param repeat_x: horizontal period for repeated aperture masking (inactive by default) (meter); the aperture is repeated by translation, and copies may overlap
   :param repeat_y: vertical period for repeated aperture masking (inactive by default) (meter); the aperture is repeated by translation, and copies may overlap
   :param shift_odd_x: for hexagonal/triangular mask patterns: horizontal shift of every 2nd (odd) vertical period by repeat_x / 2. Requires repeat_x and repeat_y. Use alignment offsets dx,dy to move whole mask as needed.
   :param shape: aperture boundary shape: ``"rectangular"`` (default) or ``"elliptical"``
   :param action: aperture domain action: ``"transmit"`` (default) or ``"absorb"``
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param name: an optional name for the element

   .. py:property:: shape

      aperture type (rectangular, elliptical)

   .. py:property:: action

      aperture type (transmit, absorb)

   .. py:property:: aperture_x

      maximum horizontal coordinate in m; zero or less removes the horizontal boundary

   .. py:property:: aperture_y

      maximum vertical coordinate in m; zero or less removes the vertical boundary

.. py:class:: impactx.elements.LongitudinalAperture(*, aperture_t=0, aperture_pt=0, offset_t=0, offset_pt=0, name=None)

   A thin element that removes particles by their arrival time and energy, e.g., particles that are lost from the RF bucket.

   Particles are kept for :math:`|t - t_0| \leq a_t` and :math:`|p_t - p_{t0}| \leq a_{pt}`.

   :param aperture_t: half-width :math:`a_t` of the accepted range in :math:`t` in m; zero or less removes this boundary
   :param aperture_pt: half-width :math:`a_{pt}` of the accepted range in :math:`p_t`; zero or less removes this boundary
   :param offset_t: center :math:`t_0` of the accepted range in :math:`t` in m, relative to the reference particle
   :param offset_pt: center :math:`p_{t0}` of the accepted range in :math:`p_t`, relative to the reference particle
   :param name: an optional name for the element

.. py:class:: impactx.elements.LongitudinalImpedance(*, circumference, frequency=[], real=[], imag=[], geometry_factor=0, num_harmonics=64, name=None)

   The longitudinal impedance of a ring, concentrated at one position, and the longitudinal space charge.
   See :ref:`Impedances of Rings <theory-ring-impedances>` for the model.

   The beam changes its energy in the periodic wakefields of its own line density, at the harmonics of the revolution frequency.
   The impedance is that of a whole turn. Use the impedance :math:`Z`, not :math:`Z/n`.

   .. code-block:: python

      from impactx import elements, impedance

      f = np.linspace(0.0, 100.0e6, 1001)
      Z = impedance.resonator(f, shunt_impedance=50.0, quality_factor=1.0, resonance=30.0e6)
      elements.LongitudinalImpedance(circumference=248.0, geometry_factor=2.5, **impedance.table(f, Z))

   For ``geometry_factor`` larger than zero, do not use the longitudinal kick of the 2.5D space charge model in addition: set :py:attr:`~impactx.ImpactX.space_charge_apply_longitudinal_kick` to ``False``.
   The reference particle does not lose energy.

   :param circumference: circumference of the ring in m
   :param frequency: frequencies of the impedance in Hz, not negative and increasing.
      The impedance is interpolated linearly, constant below the first frequency, and zero above the last frequency.
   :param real: real part of the impedance in Ohm at these frequencies
   :param imag: imaginary part of the impedance in Ohm at these frequencies, which is negative for an inductance
   :param geometry_factor: factor :math:`g` of the space charge impedance per turn :math:`Z/n = i Z_0 g / (2 \beta \gamma^2)`, e.g., :math:`g = 1 + 2 \ln(b/a)` on the axis of a uniform beam with the radius :math:`a` in a pipe with the radius :math:`b`; zero without space charge
   :param num_harmonics: number of harmonics of the revolution frequency
   :param name: an optional name for the element

   .. py:method:: set_impedance(frequency, real, imag)

      Replace the impedance, e.g., in a hook if the impedance depends on the energy of the beam.

.. py:class:: impactx.elements.LongitudinalResonator(*, circumference, shunt_impedance, quality_factor, resonance, steady_state=False, num_harmonics=64, name=None)

   A resonator in a ring that remembers its voltage from turn to turn, e.g., a mode of an RF cavity with a high quality factor.
   See :ref:`Impedances of Rings <theory-ring-impedances>` for the model.

   The beam can change from turn to turn: in contrast to :py:class:`impactx.elements.LongitudinalImpedance`, this includes the synchrotron sidebands (Robinson instability) and the filling of the cavity during an injection.
   It is the voltage of the beam only: add the voltage of the RF generator with :py:class:`impactx.elements.ShortRF` or :py:class:`impactx.elements.RFWaveform`.

   Place the element once per turn.
   Use one element for each mode, and a separate ``copy()`` for each cavity: a copy has its own voltage.
   The voltage stays in the element after the tracking, and a further call of :py:meth:`impactx.ImpactX.track_particles` continues with it.
   The reference particle does not lose energy.
   This element cannot be reversed.

   .. code-block:: python

      from impactx import elements

      cavity = elements.LongitudinalResonator(
          circumference=248.0, shunt_impedance=4.0e3, quality_factor=40.0, resonance=1.07e6
      )

   :param circumference: circumference of the ring in m
   :param shunt_impedance: shunt impedance :math:`R` in Ohm, which is the impedance at the resonance, as in :py:func:`impactx.impedance.resonator`
   :param quality_factor: quality factor :math:`Q`, larger than 0.5.
      It must be large enough for a voltage that lasts for a part of a turn, otherwise use :py:class:`impactx.elements.LongitudinalImpedance`.
   :param resonance: resonance frequency :math:`f_r` in Hz
   :param steady_state: if ``True``, the beam had the same line density in all turns before its first passage.
      Otherwise, the resonator is empty before the first passage.
   :param num_harmonics: number of harmonics of the revolution frequency that are resolved, which must include the resonance.
      The voltage is most accurate if the resonance is well below the highest harmonic.
   :param name: an optional name for the element

   .. py:property:: voltage

      Complex voltage in V that the beam induced in all previous turns, at the next passage of the reference particle, or ``None`` before the first passage.
      Its real part changes the energy of the particles.
      Set a value to start with this voltage, or ``None`` to start again.

.. py:class:: impactx.elements.PolygonAperture(*, vertices_x, vertices_y, min_radius2=0.0, repeat_x=0, repeat_y=0, shift_odd_x=False, action="transmit", dx=0, dy=0, rotation=0, name=None)

   This element defines a thin collimator element applying a transverse polygon aperture boundary defined by :math:`(x,y)` coordinates
   and optional radius below which all particles are transmitted. The vertices must define a closed curve and be ordered in the counter-clockwise direction.
   The first and last vertices must be identical.

   :param vertices_x: sequence of aperture boundary :math:`x` coordinates in m
   :param vertices_y: sequence of aperture boundary :math:`y` coordinates in m
   :param min_radius2: radius-squared of a circle fully inscribed by the polygon aperture (default 0) (meters-squared)
   :param repeat_x: horizontal period for repeated aperture masking (inactive by default) (meter); the polygon is repeated by translation and must lie inside one period, ``|x| <= repeat_x / 2`` for all vertices
   :param repeat_y: vertical period for repeated aperture masking (inactive by default) (meter); the polygon is repeated by translation and must lie inside one period, ``|y| <= repeat_y / 2`` for all vertices
   :param shift_odd_x: for hexagonal/triangular mask patterns: horizontal shift of every 2nd (odd) vertical period by repeat_x / 2. Requires repeat_x and repeat_y. Use alignment offsets dx,dy to move whole mask as needed.
   :param action: aperture domain action: ``"transmit"`` (default) or ``"absorb"``
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param name: an optional name for the element

   .. py:property:: min_radius2

      radius-squared of a fully inscribed circle. Particles with radius-squared less than this value are transmitted by the aperture and the polygon calculation is skipped.

      aperture type (transmit, absorb)

.. py:class:: impactx.elements.Collimator(*, ds, material, aperture_x=0, aperture_y=0, shape="rectangular", action="transmit", density=0, dx=0, dy=0, rotation=0, nslice=1, name=None)

   A collimator or a vacuum window of finite length, in which protons scatter and lose energy.
   See :ref:`Protons in Material <theory-protons-in-material>` for the model.

   The space without material is an exact drift.
   The reference particle and the beam envelope do not see the material.

   For example:

   .. code-block:: python

      # a copper collimator with a round opening
      elements.Collimator(ds=0.5, material="copper", aperture_x=0.03, aperture_y=0.03, shape="elliptical")

      # a tungsten jaw that covers x > 20 mm
      elements.Collimator(ds=5e-3, material="tungsten", aperture_x=0.05, dx=0.07, action="absorb")

      # a vacuum window
      elements.Collimator(ds=5e-3, material="carbon", action="absorb")

   :param ds: Segment length in m.
   :param material: ``"carbon"``, ``"aluminum"``, ``"iron"``, ``"copper"``, ``"tantalum"``, ``"tungsten"``, ``"platinum"``, ``"lead"`` for protons and negative hydrogen ions, or ``"black"`` for all particles. Particles that touch ``"black"`` material are lost.
   :param aperture_x: horizontal half-aperture in m; zero or less removes the horizontal boundary
   :param aperture_y: vertical half-aperture in m; zero or less removes the vertical boundary
   :param shape: shape of the boundary: ``"rectangular"`` (default) or ``"elliptical"``
   :param action: ``"transmit"`` (default) for an opening in the material, or ``"absorb"`` for material inside of the boundary; the material fills the whole plane if there is no boundary
   :param density: density of the material in kg/m^3, or zero for the default of the material
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

   .. py:staticmethod:: default_density(material)

      Default density of a material in kg/m^3.

.. py:class:: impactx.elements.Foil(*, areal_density, material="carbon", half_size_x=0, half_size_y=0, dx=0, dy=0, rotation=0, name=None)

   A thin foil, in which protons scatter and lose energy, e.g., to strip the electrons of injected negative hydrogen ions, see :ref:`usage-python-injection`.
   See :ref:`Protons in Material <theory-protons-in-material>` for the model.

   :param areal_density: mass per area in kg/m^2, 1 µg/cm² is 1e-5 kg/m^2
   :param material: material of the foil, see :py:class:`~impactx.elements.Collimator`
   :param half_size_x: horizontal half-size in m; zero or less for an unlimited foil
   :param half_size_y: vertical half-size in m; zero or less for an unlimited foil
   :param dx: horizontal position of the center in m
   :param dy: vertical position of the center in m
   :param rotation: rotation in the transverse plane [degrees]
   :param name: an optional name for the element

   .. py:method:: hits(only_local=False)

      Number of real particles that hit the foil since the last reset.
      A particle that hits the foil several times, e.g., in several turns, counts several times.

      :param only_local: count only the particles of this MPI rank. Otherwise, this is a collective operation.

   .. py:method:: reset_hits()

      Set the number of hits to zero.

.. py:class:: impactx.elements.LaserStripping(*, ds, xmin, xmax, ymin, ymax, bx=None, by=None, bz=None, bscale=1, laser_z, laser_wavelength, laser_level, laser_power, laser_sigma_x, laser_sigma_y, laser_sigma_t=0, laser_curvature_x=0, laser_curvature_y=0, laser_angle=None, dx=0, dy=0, rotation=0, mapsteps=500, name=None)

   Laser-assisted stripping of negative hydrogen ions to protons.
   A first magnet removes one electron, laser pulses excite the hydrogen atoms, and a second magnet removes the excited electron.
   See :ref:`theory-laser-stripping` for the model.

   The magnets are samples of the magnetic field on a uniform 3D grid, as in :py:class:`~impactx.elements.FieldMap3D`.
   The reference particle must be a negative hydrogen ion in front of the element and is a proton behind it.
   Particles that are not stripped to protons are lost.

   All parameters of the lasers are a number, or a list with one value for each of up to three pulses.
   The pulses act one after the other: the first one excites atoms from their ground state, the second one from the level of the first one.
   A number applies to all pulses.

   To feed the protons into a ring, use :py:class:`impactx.injection.ParticleBeam`.

   .. note::

      This element cannot be sliced, so a collective effect kick (space charge,
      CSR, ISR) is applied as ``K(ds/2) M(ds) K(ds/2)``: half a kick, the element,
      then the other half, at two collective solves per element
      (see :py:attr:`~impactx.ImpactX.strang_split`).

   :param ds: length of the element and of the field map in m
   :param xmin: position of the first samples in x in m
   :param xmax: position of the last samples in x in m
   :param ymin: position of the first samples in y in m
   :param ymax: position of the last samples in y in m
   :param bx: samples of the x component of the magnetic field
   :param by: samples of the y component of the magnetic field
   :param bz: samples of the z component of the magnetic field
   :param bscale: scaling factor for the magnetic field; the scaled field is in T
   :param laser_z: positions at which the laser pulses cross the beam in m, from the start of the element, in increasing order
   :param laser_wavelength: wavelengths in m
   :param laser_level: principal quantum numbers of the levels to which the pulses excite the atoms, at most 4
   :param laser_power: peak powers in W
   :param laser_sigma_x: rms sizes of the power density in the plane of the crossing in m
   :param laser_sigma_y: vertical rms sizes of the power density in m
   :param laser_sigma_t: rms lengths of the pulses times the speed of light in m, zero for a constant power
   :param laser_curvature_x: curvatures of the wavefront in the plane of the crossing in 1/m; far from the waist, this is the rms divergence divided by the rms size
   :param laser_curvature_y: vertical curvatures of the wavefront in 1/m
   :param laser_angle: angles in the horizontal plane in degrees, zero for a head-on collision; by default, the angles that excite atoms that move like the reference particle
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param mapsteps: number of integration steps
   :param name: an optional name for the element

   .. py:method:: angles(ref)

      Angles of the laser pulses in degrees for a reference particle at the element.

      :param ref: the reference particle, a :py:class:`impactx.RefPart`

   .. py:method:: counts(only_local=False)

      Number of real particles at the exit of the element since the last reset, as a dictionary with the keys ``"Hminus"``, ``"H0"`` and ``"proton"``.
      Particles that leave the field map are not counted.

      :param only_local: count only the particles of this MPI rank. Otherwise, this is a collective operation.

   .. py:method:: reset_counts()

      Set the number of particles to zero.

   .. py:staticmethod:: detachment_rate(field)

      Rate at which a negative hydrogen ion loses its outer electron in 1/s.

      :param field: electric field in the rest frame in V/m

   .. py:staticmethod:: ionization_rate(n1, n2, m, field)

      Rate at which a hydrogen atom in a parabolic state loses its electron in 1/s.

      :param n1: parabolic quantum number, larger than ``n2`` for a state with a higher energy
      :param n2: parabolic quantum number
      :param m: magnetic quantum number, zero or positive
      :param field: electric field in the rest frame in V/m

.. py:class:: impactx.elements.SoftQuadrupole(*, ds, gscale, cos_coefficients=None, sin_coefficients=None, z=None, gradient_on_axis=None, ncoef=None, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, mapsteps=10, nslice=1, name=None)

   A soft-edge quadrupole.  See :ref:`Models of Soft-Edge Elements <theory-softedge-elements>`.

   Provide **either** pre-computed Fourier coefficients (``cos_coefficients``, ``sin_coefficients``)
   **or** raw on-axis field/gradient data (``z``, ``gradient_on_axis``, ``ncoef``), not both.
   When the latter is given, Fourier coefficients are computed automatically
   using :func:`impactx.fourier_coefficients`.

   The units used for the on-axis quadrupole gradient are the same as those used for the quadrupole strength ``k`` in the element Quad.  For example, if the values used to
   describe the on-axis profile (as specified in ``cos_coefficients``, ``sin_coefficients``, or ``gradient_on_axis``) attain a peak on-axis value of 1, then the parameter
   ``gscale``, which multiplies this profile, specifies the peak value of the quadrupole field gradient on-axis, divided by the magnetic rigidity.

   In this case, ``gscale`` has units of inverse meters squared.

   :param ds: Segment length in m.
   :param gscale: Scaling factor for on-axis field gradient in inverse meters squared.
   :param cos_coefficients: array of ``float`` cosine coefficients in Fourier expansion of on-axis field gradient dBy/dx
            (optional); default is a tanh fringe field model based on `<http://www.physics.umd.edu/dsat/docs/MaryLieMan.pdf>`__
   :param sin_coefficients: array of ``float`` sine coefficients in Fourier expansion of on-axis field gradient dBy/dx
            (optional); default is a tanh fringe field model based on `<http://www.physics.umd.edu/dsat/docs/MaryLieMan.pdf>`__
   :param z: array of longitudinal positions in m, covering the element from entry (``min(z)``) to exit (``max(z)``); the range is scaled to ``ds`` (alternative to Fourier coefficients)
   :param gradient_on_axis: array of on-axis field gradient dBy/dx values, typically normalized to a peak absolute value of 1; multiplied by ``gscale`` (alternative to Fourier coefficients)
   :param ncoef: number of Fourier coefficients to compute (alternative to Fourier coefficients)
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param mapsteps: number of integration steps per slice used for map and reference particle push in applied fields
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.ChrSoftQuadrupole(ds, gscale, cos_coefficients, sin_coefficients, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, unit=0, mapsteps=10, nslice=1, name=None)

   A chromatic (paraxial) model of a soft-edge quadrupole.  See :ref:`Models of Soft-Edge Elements <theory-softedge-elements>`.

   The vector potential components :math:`A_x`, :math:`A_y`, and :math:`A_z` are expanded in :math:`(x,y)` through terms of degree 4, as reconstructed based on the user-supplied Fourier coefficients of the on-axis quadrupole gradient. Like other chromatic elements, a paraxial expansion of the Hamiltonian is made (to second degree in the transverse mechanical momenta). Tracking is performed using symplectic integration via a 3-term splitting of the Hamiltonian.

   Provide **either** pre-computed Fourier coefficients (``cos_coefficients``, ``sin_coefficients``)
   **or** raw on-axis field/gradient data (``z``, ``gradient_on_axis``, ``ncoef``), not both.
   When the latter is given, Fourier coefficients are computed automatically
   using :func:`impactx.fourier_coefficients`.

   Spin tracking in this element currently uses a model that is identical to the model used in ``SoftQuadrupole``.  A refinement of this model will be added.

   The units used for the on-axis quadrupole gradient are the same as those used for the quadrupole strength ``k`` in the element Quad.  For example, if the values used to
   describe the on-axis profile (as specified in ``cos_coefficients``, ``sin_coefficients``, or ``gradient_on_axis``) attain a peak on-axis value of 1, then the parameter
   ``gscale``, which multiplies this profile, specifies the peak value of the quadrupole field gradient on-axis, divided by the magnetic rigidity.

   In this case, ``gscale`` has units of inverse meters squared.

   :param ds: Segment length in m.
   :param gscale: Scaling factor for on-axis field gradient in inverse meters squared OR in Tesla per meter
   :param cos_coefficients: array of ``float`` cosine coefficients in Fourier expansion of on-axis field gradient dBy/dx
            (optional); default is a tanh fringe field model based on `<http://www.physics.umd.edu/dsat/docs/MaryLieMan.pdf>`__
   :param sin_coefficients: array of ``float`` sine coefficients in Fourier expansion of on-axis field gradient dBy/dx
            (optional); default is a tanh fringe field model based on `<http://www.physics.umd.edu/dsat/docs/MaryLieMan.pdf>`__
   :param z: array of longitudinal positions in m, covering the element from entry (``min(z)``) to exit (``max(z)``); the range is scaled to ``ds`` (alternative to Fourier coefficients)
   :param gradient_on_axis: array of on-axis field gradient dBy/dx values, typically normalized to a peak absolute value of 1; multiplied by ``gscale`` (alternative to Fourier coefficients)
   :param ncoef: number of Fourier coefficients to compute (alternative to Fourier coefficients)
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param unit: specification of units for the quadrupole gradient parameter gscale (by default, this is normalized by magnetic rigidity)
   :param mapsteps: number of integration steps per slice used for map and reference particle push in applied fields
   :param nslice: number of slices used for the application of space charge
   :param name: an optional name for the element

.. py:class:: impactx.elements.SpinMap(*, v, A, ds=0, dx=0, dy=0, rotation=0, name=None)

   A custom, user-specified spin map that acts on the spin 3-vector :math:`(s_x,s_y,s_z)`.  Spin maps are specified in the Lie-algebraic form:

   .. math::

      \vec{s}_f = M(\zeta)\vec{s}_i,\quad\quad M(\zeta)=e^{v\cdot L}e^{A\Delta\zeta\cdot L}.

   Here :math:`v` is a 3-vector that defines the axis and angle of rotation at the phase space design point, and :math:`A` is a 3x6 matrix that defines the spin-orbit coupling for particles not on the design point.
   Also, :math:`\Delta\zeta=(x,p_x,y,p_y,t,p_t)` denotes the 6-vector of phase space variables as deviations from the design orbit. The quantities :math:`L_x`, :math:`L_y`, and :math:`L_z` are standard 3x3 matrices that define a basis for the Lie algebra :math:`so(3)`.

   The vector components :math:`v(i)` and the matrix elements :math:`A(i,j)` are indexed beginning with 1, so that :math:`i=1,2,3` and :math:`j=1,2,3,4,5,6`.
   The vector :math:`v` and the matrix :math:`A` are defaulted to zero, so only entries that differ from zero need to be specified.

   The matrix :math:`A` multiplies the phase space vector :math:`(x,p_x,y,p_y,t,p_t)`, where coordinates :math:`(x,y,t)` have units of m
   and momenta :math:`(p_x,p_y,p_t)` are dimensionless.  The three components output are dimensionless.  So, for example, :math:`A(1,1)` has units of 1/m, and :math:`A(1,2)` is dimensionless.
   All three components of :math:`v` are dimensionless.

   :param v: a 1-indexed, 3x1, axis-angle vector that defines the spin rotation at the phase space design point
   :param A: a 1-indexed, 3x6, spin-orbit coupling matrix to multiply with the phase space vector :math:`(x,p_x,y,p_y,t,p_t)` that defines the spin rotation for off-design particles
   :param ds: length associated with a user-defined linear element (defaults to 0), in m
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param name: an optional name for the element

   .. note::

      This element cannot be sliced, so a collective effect kick (space charge,
      CSR, ISR) is applied as ``K(ds/2) M(ds) K(ds/2)``: half a kick, the element
      map, then the other half, at two collective solves per element
      (see :py:attr:`~impactx.ImpactX.strang_split`).
      Model it as several shorter elements to resolve collective effects along
      its length.

.. py:class:: impactx.elements.ThinDipole(*, theta, rc, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   A general thin dipole element.

   :param theta: Bend angle (degrees)
   :param rc: Effective curvature radius (meters)
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

   Reference:

   * G. Ripken and F. Schmidt, Thin-Lens Formalism for Tracking, CERN/SL/95-12 (AP), 1995.

.. py:class:: impactx.elements.TransverseImpedance(*, plane, circumference, tune, beta, frequency, real, imag, alpha=0, num_harmonics=64, name=None)

   The transverse (dipole) impedance of a ring in one plane, concentrated at one position.
   See :ref:`Impedances of Rings <theory-ring-impedances>` for the model and its sign convention.

   The beam is deflected by the wakefields of its oscillations in this turn and in all previous turns.
   The positions in the previous turns follow from the tune and the Twiss parameters at the position of the element.
   For a resonator that remembers its voltage instead, see :py:class:`impactx.elements.TransverseResonator`.

   Do not use this element with :py:attr:`~impactx.ImpactX.particle_bc` ``"periodic"``: for a beam that fills the ring, the element needs the arrival time of the particles without a wrap to the revolution period.
   The element cannot be reversed.

   :param plane: plane of the oscillation and of the deflection: ``"x"`` or ``"y"``
   :param circumference: circumference of the ring in m
   :param tune: betatron tune in this plane, including the integer part
   :param beta: Twiss :math:`\beta` at the element in m
   :param frequency: frequencies of the impedance in Hz, not negative and increasing.
      The impedance is interpolated linearly, constant below the first frequency, and zero above the last frequency.
   :param real: real part of the impedance in Ohm/m at these frequencies
   :param imag: imaginary part of the impedance in Ohm/m at these frequencies, which is negative for an inductive impedance
   :param alpha: Twiss :math:`\alpha` at the element
   :param num_harmonics: number of harmonics of the revolution frequency
   :param name: an optional name for the element

   .. py:method:: set_impedance(frequency, real, imag)

      Replace the impedance, e.g., in a hook if the impedance depends on the energy of the beam.

.. py:class:: impactx.elements.TransverseResonator(*, plane, circumference, shunt_impedance, quality_factor, resonance, num_harmonics=64, name=None)

   A transverse (dipole) resonator in a ring that remembers its voltage from turn to turn, e.g., a dipole mode of an RF cavity with a high quality factor.
   See :ref:`Impedances of Rings <theory-ring-impedances>` for the model.

   The beam can change from turn to turn: in contrast to :py:class:`impactx.elements.TransverseImpedance`, this includes the synchrotron sidebands (head-tail modes) and fast changes of the amplitude, and the tune and the Twiss parameters are not needed.

   All particles should be within half a revolution period of the reference particle, like in a bunch.
   For a beam that fills the ring and has a spread of its energy, use :py:class:`impactx.elements.TransverseImpedance`.

   Place the element once per turn.
   Use one element for each mode, and a separate ``copy()`` for each cavity: a copy has its own voltage.
   The resonator is empty before the first passage of the beam.
   The voltage stays in the element after the tracking, and a further call of :py:meth:`impactx.ImpactX.track_particles` continues with it.
   This element cannot be reversed.

   .. code-block:: python

      from impactx import elements

      mode = elements.TransverseResonator(
          plane="x", circumference=248.0, shunt_impedance=1.0e6, quality_factor=100.0, resonance=8.0e6
      )

   :param plane: plane of the oscillation and of the deflection: ``"x"`` or ``"y"``
   :param circumference: circumference of the ring in m
   :param shunt_impedance: shunt impedance :math:`R` in Ohm/m, which is the impedance at the resonance, as in :py:func:`impactx.impedance.transverse_resonator`
   :param quality_factor: quality factor :math:`Q`, larger than 0.5.
      It must be large enough for a voltage that lasts for a part of a turn, otherwise use :py:class:`impactx.elements.TransverseImpedance`.
   :param resonance: resonance frequency :math:`f_r` in Hz
   :param num_harmonics: number of harmonics of the revolution frequency that are resolved, which must include the resonance.
      The voltage is most accurate if the resonance is well below the highest harmonic.
   :param name: an optional name for the element

   .. py:property:: voltage

      Complex deflecting voltage in V that the beam induced in all previous turns, at the next passage of the reference particle, or ``None`` before the first passage.
      Its real part deflects the particles.
      Set a value to start with this voltage, or ``None`` to start again.

.. py:class:: impactx.elements.TaperedPL(*, k, taper, unit=0, dx=0, dy=0, rotation=0, aperture_x=0, aperture_y=0, name=None)

   A thin nonlinear plasma lens with transverse (horizontal) taper

   .. math::

      B_x = g \left( y + \frac{xy}{D_x} \right), \quad \quad B_y = -g \left(x + \frac{x^2 + y^2}{2 D_x} \right)

   where :math:`g` is the (linear) field gradient in T/m and :math:`D_x` is the targeted horizontal dispersion in m.

   :param k:  integrated focusing strength in m^(-1) (if unit = 0)
              = (length in m) * (magnetic field gradient :math:`g` in T/m) / (magnetic rigidity in T-m)
          OR  integrated focusing strength in T (if unit = 1)
              = (length in m) * (magnetic field gradient :math:`g` in T/m)
   :param taper: horizontal taper parameter in m^(-1)
              = 1 / (target horizontal dispersion :math:`D_x` in m)
   :param unit: specification of units for plasma lens focusing strength
   :param dx: horizontal translation error in m
   :param dy: vertical translation error in m
   :param rotation: rotation error in the transverse plane [degrees]
   :param aperture_x: horizontal half-aperture (elliptical) in m
   :param aperture_y: vertical half-aperture (elliptical) in m
   :param name: an optional name for the element

   .. py:property:: k

      integrated plasma lens focusing strength in 1/m (or T)

   .. py:property:: taper

      horizontal taper parameter in 1/m

   .. py:property:: unit

      unit specification for plasma lens focusing strength


Methods
"""""""

Each lattice element provides a ``.to_dict()`` method, which can be used to serialize its configuration.


.. py:function:: elements.transformation.insert_element_every_ds(list, ds, element)

   Insert an element every s into an element list.

   Splits up every element that is on s = N * ds for N>0.

   Returns a new lattice. Elements that are not split are the same objects as in the
   lattice given, so changing one afterwards changes both lattices. An element that a
   split falls inside is replaced by two new elements covering its halves: these carry
   its parameters, but a Python subclass and any attributes on it do not carry over.

   :param list: element lattice list
   :param ds: spacing in meters along s to add an element
   :param element: the extra element to add every s


.. _usage-python-field-maps:

Field Maps
----------

The module ``impactx.field_maps`` reads, completes and writes the fields of :py:class:`impactx.elements.FieldMap3D` elements.
All functions describe a field map as a dictionary with keyword arguments of this element: ``ds``, ``xmin``, ``xmax``, ``ymin``, ``ymax``, and the components of the fields.

.. code-block:: python

   from impactx import elements, field_maps

   # one octant of a dipole magnet, positions in cm and field in Gauss
   fields = field_maps.read_table("magnet.txt", length_unit=1.0e-2, field_unit=1.0e-4)
   fields = field_maps.mirror(fields, "x", "tangential")
   fields = field_maps.mirror(fields, "y", "normal")
   fields = field_maps.mirror(fields, "-z", "tangential")
   magnet = elements.FieldMap3D(**fields, follow_orbit=True, int_order=4, mapsteps=50)

   # RF cavity with rotational symmetry
   fields = field_maps.read_superfish("cavity.txt", max_radius=0.03)
   cavity = elements.FieldMap3D(**fields, escale=1.0 / ref.mass_MeV, freq=805.0e6, phase=-20.0)

   # electrostatic lens with rotational symmetry, field in MV/m
   fields = field_maps.from_axisymmetric(r, z, er, ez)
   lens = elements.FieldMap3D(**fields, escale=ref.charge_qe / ref.mass_MeV)

Field maps in openPMD files have the layout of the external fields of WarpX: a mesh ``B`` for a static magnetic field, and a mesh ``E`` for an electric field.
The file does not record if the electric field is static or the one of an RF field: this is selected with the parameter ``freq`` of the element.
ImpactX adds an optional mesh ``B_rf`` for the magnetic field of the RF field.

.. py:function:: impactx.field_maps.read_table(file, columns=("x", "y", "z", "bx", "by", "bz"), length_unit=1.0, field_unit=1.0, **kwargs)

   Read a field map from a text file with one line per grid point, in any order.

   :param file: file name
   :param columns: names of the columns: ``x``, ``y``, ``z``, and the components of the fields (``bx``, ..., ``ex``, ..., ``cbx``, ...); columns with other names are ignored
   :param length_unit: unit of the positions in m
   :param field_unit: factor for the samples, e.g., ``1.0e-4`` for a magnetic field in Gauss
   :param kwargs: further arguments of :py:func:`numpy.loadtxt`, such as ``skiprows``
   :return: field map

.. py:function:: impactx.field_maps.mirror(fields, axis, field_lines)

   Complete a field map that covers only one side of a symmetry plane.
   The plane contains the first or the last samples in the direction of ``axis``. For ``"x"`` and ``"y"``, this is the plane :math:`x = 0` or :math:`y = 0`.

   :param fields: field map
   :param axis: direction normal to the symmetry plane: ``"x"``, ``"y"``, ``"-z"`` to add the mirror image before the first plane in z, or ``"z"`` to add it after the last one
   :param field_lines: ``"normal"`` if the field lines cross the plane at a right angle, such as the midplane :math:`y = 0` of a dipole magnet, or ``"tangential"`` if they do not cross it, such as its plane :math:`x = 0`. For an RF field, these are the lines of the electric field.
   :return: completed field map

.. py:function:: impactx.field_maps.from_axisymmetric(r, z, radial, axial, half_width=None, num_samples=None, field="e", azimuthal=None)

   Field map on a Cartesian grid from a field with rotational symmetry.

   :param r: radii of the samples in m, starting at the axis
   :param z: positions of the samples in m, with a uniform distance
   :param radial: samples of the radial component, with the shape ``(nr, nz)``
   :param axial: samples of the longitudinal component, with the shape ``(nr, nz)``
   :param half_width: half of the width of the Cartesian grid in m, by default the largest radius. The field is extrapolated outside of the largest radius, in the corners of the grid: use the aperture of the element for particles that do not stay inside.
   :param num_samples: number of samples in x and in y, by default two per sample in the radius
   :param field: ``"e"`` for an electric field, or ``"b"`` for a static magnetic field
   :param azimuthal: samples of the azimuthal component of the magnetic field of the RF field, times the speed of light, in the unit of the electric field
   :return: field map

.. py:function:: impactx.field_maps.read_superfish(file, max_radius=None, half_width=None, num_samples=None)

   Read the field of an RF cavity from a table of the program SF7 of Poisson Superfish.

   :param file: file name of a table on a rectangular grid, with the columns Z, R, Ez, Er, \|E\| and H
   :param max_radius: ignore samples at larger radii in m, for tables that extend into the walls of the cavity
   :param half_width: half of the width of the Cartesian grid in m, see :py:func:`impactx.field_maps.from_axisymmetric`
   :param num_samples: number of samples in x and in y, see :py:func:`impactx.field_maps.from_axisymmetric`
   :return: field map, with the electric field and the magnetic field times the speed of light in MV/m

.. py:function:: impactx.field_maps.read_openpmd(openpmd_path)

   Read a field map from the first iteration in an openPMD file.
   Samples of the RF magnetic field are multiplied with the speed of light.

   :param openpmd_path: path to the openPMD series
   :return: field map in SI units

.. py:function:: impactx.field_maps.write_openpmd(openpmd_path, *, ds, xmin, xmax, ymin, ymax, **components)

   Write a field map to an openPMD file, e.g., for the inputs file of ImpactX.
   This needs the Python package ``openpmd-api``.

   :param openpmd_path: path to the openPMD series
   :param ds: length of the map in m
   :param xmin: position of the first samples in x in m
   :param xmax: position of the last samples in x in m
   :param ymin: position of the first samples in y in m
   :param ymax: position of the last samples in y in m
   :param components: samples of the fields, with a static magnetic field in T and an electric or RF field in V/m


.. _usage-python-linac:

Linacs and Online Models
------------------------

The module ``impactx.linac`` describes linacs in the units and names of the machine, creates ImpactX lattices from this description, and provides beam instrumentation and an online model, e.g., for a virtual accelerator.
See the :ref:`SNS <examples-sns-linac>` and :ref:`ESS <examples-ess-linac>` examples.

.. py:class:: impactx.linac.LinacLattice

   Elements and RF cavities of a linac.
   The settings of the elements and of the cavities can be changed at any time, :py:meth:`~impactx.linac.LinacLattice.build` creates the ImpactX lattice for the current settings.

   For example:

   .. code-block:: python

      from impactx.linac import LinacLattice

      linac = LinacLattice.from_xml("sns_linac.xml", ["MEBT", "DTL1"])
      linac.set_timing(sim.beam.ref)

      linac["MEBT_Mag:QH01"].settings["gradient"] = -34.0  # T/m
      linac["MEBT1"].phase += 5.0  # degrees

      sim.lattice.extend(linac.build(sim.beam.ref, ds_max=0.01))

   .. py:property:: elements

      list of :py:class:`~impactx.linac.LinacElement`

   .. py:property:: cavities

      dictionary of :py:class:`~impactx.linac.Cavity`

   .. py:property:: sequences

      dictionary with the positions of the start and end of each sequence in m

   .. py:property:: length

      total length in m

   .. py:staticmethod:: from_xml(file, sequences=None)

      Read a lattice from a linac XML file, in the format of the linac lattices of PyORBIT for SNS and ESS.

      :param file: file name
      :param sequences: names of the consecutive sequences to read; all sequences by default

   .. py:method:: select(kind=None, sequence=None)

      List of all elements of a kind and/or in a sequence.
      A single element or cavity is available by its name, as ``linac[name]``.

   .. py:method:: add_marker(name, s, sequence="")

      Add a marker at a position, in m from the start of the lattice, e.g., for an instrument.

   .. py:method:: set_timing(ref, **kwargs)

      Time the RF cavities to the arrival of the reference particle for the current settings, with the same options as :py:meth:`~impactx.linac.LinacLattice.build`.
      The phase of the reference particle in the center of the first gap of each cavity becomes the phase of the cavity.

      Each cavity keeps its timing when settings are changed later.
      The phase that the particles see then changes with their time of flight, as in the accelerator.

      :param ref: reference particle at the entrance of the lattice

   .. py:method:: build(ref, *, gap_model="ttf", field_sequences=(), quad_profile=None, gap_profile=None, ds_max=None, dz_field=1e-3, dz_step=2e-3, apertures=True, insert=None)

      Create the list of ImpactX elements for the current settings.
      Cavities that are not timed yet are timed here.

      :param ref: reference particle at the entrance of the lattice, which is not modified
      :param gap_model: model of the thin RF gaps, see :py:class:`impactx.elements.RFGap`: ``"ttf"`` uses transit time factors that depend on the velocity, ``"constant"`` uses the constant effective voltage of the gap
      :param field_sequences: sequences in which all RF gaps and quadrupoles are represented by their distributed, possibly overlapping on-axis fields, see :py:class:`impactx.elements.OnAxisFieldMap`; ``True`` selects all sequences
      :param quad_profile: function that returns the profile of the gradient for a :py:class:`~impactx.linac.LinacElement`, e.g., from :py:func:`impactx.linac.enge_profile`, or ``None`` for a hard-edge quadrupole
      :param gap_profile: function that returns the profile of the RF field for a :py:class:`~impactx.linac.LinacElement`; by default, the field file of the gap is read
      :param ds_max: maximum distance of space charge kicks in m
      :param dz_field: distance of the samples of distributed fields in m
      :param dz_step: step size of the tracking in distributed fields in m
      :param apertures: include the apertures of the magnets and gaps
      :param insert: dictionary of ImpactX elements, or lists of these, that replace the markers of the given names

.. py:class:: impactx.linac.LinacElement

   An element of a linac at a fixed position, with the attributes ``name``, ``kind``, ``s`` (center, in m), ``length`` (in m), ``sequence``, and the dictionary ``settings``.
   The settings depend on the ``kind``:

   * ``"quad"``: ``gradient`` [T/m]; ``multipoles``
   * ``"bend"``: ``angle``, ``e1``, ``e2`` [rad]; ``multipoles``
   * ``"solenoid"``: ``field`` [T]
   * ``"gap"``: ``cavity`` (name); ``voltage`` [V]; ``effective_voltage`` [V], including the transit time factor; ``ttf_T``, ``ttf_S``; ``mode``; ``field_file``
   * ``"hcorrector"``, ``"vcorrector"``: ``field`` [T], ``effective_length`` [m]
   * ``"kicker"``: ``field_x``, ``field_y`` [T]
   * ``"window"``: ``material``, see :py:class:`impactx.elements.Collimator`; ``density_factor``, relative to the default density of the material
   * ``"marker"``: ``type``

   Magnets and gaps can also have ``aperture_x``, ``aperture_y`` (half-apertures in m) and ``aperture_shape``, and the alignment errors ``dx``, ``dy`` [m] and ``rotation`` [degrees].

.. py:class:: impactx.linac.Cavity

   An RF cavity, i.e., one or more gaps that share a power source, with the attributes ``name``, ``frequency`` [Hz], ``amplitude`` (relative to the voltage of the gaps), and ``phase`` [degrees] of the reference particle in the center of the first gap, see :py:meth:`impactx.linac.LinacLattice.set_timing`.
   The energy gain is proportional to the charge and to the cosine of the phase: negative ions are accelerated at phases around 180 degrees.

.. py:function:: impactx.linac.enge_profile(length, diameter, coefficients=ENGE_COEFFICIENTS, cutoff=1e-3, dz=2e-4)

   Profile of a quadrupole gradient with Enge fall-off at both ends.

   :param length: effective length of the quadrupole in m
   :param diameter: diameter of the aperture in m, which is the length scale of the fringe fields
   :param coefficients: coefficients of the polynomial in the exponent of the Enge function
   :param cutoff: relative level at which the profile ends
   :param dz: distance of the samples in m
   :return: positions relative to the center in m, and the profile in 1/m with an integral of 1

.. py:function:: impactx.linac.pmq_profile(length, inner_radius, outer_radius, cutoff=1e-2, dz=2e-4)

   Profile of the gradient of a permanent magnet quadrupole of the Halbach type, see `DOI:10.1016/0029-554X(81)90477-8 <https://doi.org/10.1016/0029-554X(81)90477-8>`__.

   :param length: length of the magnet in m
   :param inner_radius: inner radius of the magnet material in m
   :param outer_radius: outer radius of the magnet material in m
   :param cutoff: relative level at which the profile ends
   :param dz: distance of the samples in m
   :return: positions relative to the center in m, and the profile in 1/m with an integral of 1

.. py:function:: impactx.linac.read_axis_field(file)

   Read an on-axis field from a text file with two columns: the position relative to the center in m, and the field in arbitrary units.

   :return: positions relative to the center in m, and the profile in 1/m with an integral of 1

.. py:class:: impactx.linac.Instrument(name)

   Base class of all instruments. An instrument reads the beam during tracking.

   .. py:property:: element

      ImpactX element for the lattice

   .. py:property:: reading

      dictionary of the values that were measured when the beam passed the element for the last time

   .. py:method:: measure(beam, moments)

      To be implemented by an instrument: measure the beam and return a dictionary.

      :param beam: the particle container
      :param moments: dictionary of the beam moments, or ``None`` if all particles are lost

.. py:class:: impactx.linac.BeamPositionMonitor(name, frequency)

   Reads the position ``x``, ``y`` [m] of the centroid, its arrival ``phase`` [degrees] at the frequency of the monitor [Hz], and the ``amplitude`` [C] of the Fourier component of the beam at this frequency, for a Gaussian beam of the same rms length.

.. py:class:: impactx.linac.CurrentMonitor(name)

   Reads the ``charge`` [C] of the beam.

.. py:class:: impactx.linac.WireScanner(name, bins=50)

   Reads the projected profiles of the beam: ``x_axis`` [m], ``x_profile`` [C], ``x_mean``, ``x_rms`` [m], and the same for ``y``.

.. py:class:: impactx.linac.Screen(name, bins=(50, 50))

   Reads the transverse ``image`` [C] of the beam, with the index order y, x; and ``x_axis``, ``y_axis``, ``x_mean``, ``y_mean`` [m].

.. py:class:: impactx.linac.LinacModel(sim, linac, bunch_frequency, instruments=(), checkpoint_distance=10.0, margin=1.0, options=None)

   Online model of a linac that is updated and tracked repeatedly.
   Changes are tracked from the last checkpoint in front of the first changed element.
   The lost particles of the simulation, e.g., in the output ``particles_lost``, are the ones for the current settings.
   Particle spin is not supported.

   This class has the interface of the models of the virtual accelerator `virtaccl <https://github.com/PyORBIT-Collaboration/virtual-accelerator>`__.

   The settings are, by the names of the elements and cavities: ``dB/dr`` [T/m] of quadrupoles, ``B`` [T] of correctors, and ``phase`` [rad] and ``amp`` of RF cavities.

   The measurements are, by the names of the instruments:

   * :py:class:`~impactx.linac.BeamPositionMonitor`: ``x_avg``, ``y_avg`` [m], ``phi_avg`` [rad], ``amp_avg`` [A], ``frequency`` [Hz].
     The phase is the one of the arrival time of the centroid, plus 180 degrees.
   * :py:class:`~impactx.linac.WireScanner`: ``x_histogram`` with columns for the position [m] and the profile, ``x_avg``, ``x_sigma`` [m], and the same for ``y``, ``bin_number``
   * :py:class:`~impactx.linac.Screen`: ``xy_histogram``, ``x_axis``, ``y_axis``, ``x_avg``, ``y_avg`` [m]
   * :py:class:`~impactx.linac.CurrentMonitor`: ``current`` [A]

   :param sim: simulation with initialized grids; its beam and reference particle are the beam at the entrance of the linac, and its lattice is replaced
   :param linac: lattice with the design settings
   :param bunch_frequency: frequency of the bunches in Hz, for the conversion from charge to average current
   :param instruments: instruments, which replace the markers of the same names
   :param checkpoint_distance: distance of the checkpoints from which tracking can continue in m
   :param margin: distance between a changed element and the checkpoint in front of it in m; for distributed fields, this must be longer than the extent of a field from the center of its element
   :param options: dictionary with options of :py:meth:`impactx.linac.LinacLattice.build`

   .. py:method:: get_settings(setting_names=None)

      Current settings, as a dictionary of dictionaries.

   .. py:method:: update_optics(changed_optics)

      Change settings, given as a dictionary of dictionaries. The beam is not tracked yet.

   .. py:method:: reset_optics()

      Return to the design settings.

   .. py:method:: track()

      Track the beam, if settings have changed.

   .. py:method:: force_track()

      Track the beam from the start of the linac.

   .. py:method:: get_measurements(measurement_names=None)

      Measurements of the last tracking, as a dictionary of dictionaries.


.. _usage-python-injection:

Injection into Rings
--------------------

The module ``impactx.injection`` adds particles to the beam in every turn, e.g., for charge-exchange injection of negative hydrogen ions through a stripping foil, and moves the closed orbit at the injection point to paint the beam.
See the :ref:`SNS example <examples-sns-ring-injection>`.

.. py:class:: impactx.injection.Injector(x=None, y=None, t=None, *, npart, charge_C, turns, beam=None, foil=None, seed=0)

   Adds protons to the beam at the start of every turn.
   The injection point is the start of the lattice.
   Use an instance as a hook.
   The beam can be empty before the first turn:

   .. code-block:: python

      from impactx.injection import Injector, Joho, UniformBunch

      foil = elements.Foil(areal_density=400e-5, material="carbon")  # 400 ug/cm^2
      sim.lattice.extend([foil, *ring])  # ring: list of elements

      sim.hook["before_period"] = Injector(
          x=Joho(3, emitt=0.25e-6, beta=12.6),
          y=Joho(3, emitt=0.25e-6, beta=11.5),
          t=UniformBunch(-80.0, 80.0, sigma_pt=2.0e-4),
          npart=100,
          charge_C=2.2e-8,
          turns=1000,
          foil=foil,
      )
      sim.periods = 1000
      sim.track_particles()

   If there is a foil at the injection point, put it first in the lattice: the injected particles scatter in it, too.

   :param x: distribution of (x, px), relative to the reference particle: a function of the number of particles, the turn, and a ``numpy.random.Generator``, which returns the arrays of positions and momenta, e.g., :py:class:`~impactx.injection.Joho`
   :param y: distribution of (y, py)
   :param t: distribution of (t, pt), e.g., :py:class:`~impactx.injection.UniformBunch`
   :param beam: distribution of (x, px, y, py, t, pt) instead of the ones in the planes: a function that returns all six arrays, e.g., :py:class:`~impactx.injection.ParticleBeam`
   :param npart: number of simulation particles per turn, on all MPI ranks together
   :param charge_C: charge that arrives at the injection point per turn in C
   :param turns: number of turns with injection, from the start of :py:meth:`~impactx.ImpactX.track_particles`: every call of it starts with turn 0, and with the same random numbers
   :param foil: stripping foil of carbon, an :py:class:`impactx.elements.Foil`; ions that miss the foil and ions that are not stripped to protons do not enter the ring; without a foil, all particles do
   :param seed: seed of the random numbers

   .. py:method:: injected(only_local=False)

      Number of real particles that were injected.

      :param only_local: count only the particles of this MPI rank; otherwise, this is a collective operation

   .. py:method:: missed(only_local=False)

      Number of real particles that missed the foil.

   .. py:method:: not_stripped(only_local=False)

      Number of real particles that left the foil as H\ :sup:`-` or H\ :sup:`0`.

.. py:class:: impactx.injection.Joho(order, emitt, beta, alpha=0.0, center=0.0, center_p=0.0)

   Binomial (Joho) distribution in one phase space plane.
   The density in phase space is proportional to :math:`(1 - J/J_\mathrm{max})^{\mathrm{order}-1}` for the action :math:`J < J_\mathrm{max}`: a hollow ring (K-V distribution) for the limit 0, a uniformly filled ellipse for 1, and nearly Gaussian for a large order.

   :param order: order of the distribution
   :param emitt: rms emittance in m rad; all particles are in an ellipse with the emittance ``2 (order + 1) emitt``
   :param beta: Twiss beta in m
   :param alpha: Twiss alpha
   :param center: center in the position in m, a number or a function of the turn
   :param center_p: center in the momentum, a number or a function of the turn

.. py:class:: impactx.injection.UniformBunch(t_min, t_max, pt=0.0, sigma_pt=0.0)

   Uniform distribution in time with a Gaussian energy spread.
   All parameters are numbers or functions of the turn, e.g., for longitudinal painting.

   :param t_min: start of the injected bunch in m, relative to the reference particle
   :param t_max: end of the injected bunch in m
   :param pt: mean energy deviation, as in the phase space variable ``pt``
   :param sigma_pt: rms energy spread

.. py:class:: impactx.injection.ParticleBeam(x, px, y, py, t, pt, w=None)

   Draws particles from a given beam, with all correlations between the planes.
   Use this for a beam that was tracked before, e.g., through an :py:class:`impactx.elements.LaserStripping`.

   :param x, px, y, py, t, pt: arrays of the phase space of the particles, relative to the reference particle; with MPI, the beam is the sum of the arrays of all ranks, which can have different numbers of particles: create the instance on all ranks
   :param w: weights of the particles, all equal by default

.. py:class:: impactx.injection.OrbitBump(lattice, ref, xkickers=(), ykickers=())

   A closed orbit bump at the start of a ring.
   The kicks are calculated from the linear transfer maps such that the closed orbit has the requested position and angle at the start of the lattice, and is not changed outside of the kickers.
   Nonlinear elements between the kickers, e.g., sextupoles, leave a residual orbit.

   Kickers in the first half of the ring are after the start of the lattice, and kickers in the second half are before it.
   Two kickers per plane are needed on each side.

   Set the bump in every turn in the ``before_period`` hook, before particles are injected:

   .. code-block:: python

      from impactx.injection import OrbitBump, root_waveform

      bump = OrbitBump(sim.lattice, sim.beam.ref, xkickers=["h1", "h2", "h3", "h4"])
      x_orbit = root_waveform(1000, start=0.047, end=0.023)

      def before_turn(sim):
          bump.set(x=x_orbit(sim.tracking_period))
          injector(sim)

      sim.hook["before_period"] = before_turn

   :param lattice: the ring, which starts at the position of the bump
   :param ref: reference particle at the start of the lattice
   :param xkickers: names of the thin :py:class:`impactx.elements.Kicker` that deflect in x
   :param ykickers: names of the thin :py:class:`impactx.elements.Kicker` that deflect in y

   .. py:method:: kicks(x=0.0, px=0.0, y=0.0, py=0.0)

      Kicks for an orbit at the start of the lattice, as a list of tuples of the element, the name of the attribute (``xkick`` or ``ykick``), and the kick.

   .. py:method:: set(x=0.0, px=0.0, y=0.0, py=0.0)

      Set the kickers in the lattice for an orbit at the start of the lattice.

.. py:function:: impactx.injection.root_waveform(turns, start, end)

   A bump that changes with the square root of the time.
   With this waveform, the painted beam has a uniform density.

   :param turns: duration in turns
   :param start: value in turn 0
   :param end: value after the last turn
   :return: function of the turn

.. py:function:: impactx.injection.stripping_fractions(areal_density, kin_energy_MeV)

   Fractions of the charge states of negative hydrogen ions behind a carbon foil.
   The cross sections are measured at 800 MeV and scaled with :math:`1/\beta^2` to other energies, see `W. Chou et al. (2006) <https://arxiv.org/abs/physics/0611157>`__ and `M. S. Gulley et al., Phys. Rev. A 53, 3201 (1996) <https://doi.org/10.1103/PhysRevA.53.3201>`__.

   :param areal_density: mass per area of the foil in kg/m\ :sup:`2`; 1 µg/cm\ :sup:`2` is 1e-5 kg/m\ :sup:`2`
   :param kin_energy_MeV: kinetic energy of the ions in MeV
   :return: named tuple with the fractions ``h_minus``, ``h_zero``, and ``proton``


.. _usage-python-programs:

Time-Dependent Elements
-----------------------

The module ``impactx.programs`` changes elements during tracking, e.g., the voltage and phase of the RF cavities in a ring, or the strength of magnets.
See the :ref:`SNS example <examples-sns-ring-rf>`.

.. py:class:: impactx.programs.RFProgram(lattice, names, harmonic, voltage, *, phase=None, rigidity=None, above_transition=False, circumference=None)

   Voltage, frequency and phase of the RF cavities in a ring as functions of the time.
   Use it as the hook ``before_period``.

   .. code-block:: python

      from impactx.programs import RFProgram, table

      # ramp the voltage to 40 kV in 0.5 ms
      sim.hook["before_period"] = RFProgram(
          sim.lattice, "cavity", harmonic=1, voltage=table([0.0, 0.5e-3], [0.0, 40.0e3])
      )

   In every turn, the frequency is the harmonic of the revolution frequency of the reference particle.
   The phase is relative to the arrival of the reference particle at each cavity: it does not gain energy at -90 degrees, which is stable below transition, and at +90 degrees, which is stable above transition.
   Magnets that are normalized by the momentum of the reference particle follow its energy.

   For several harmonics or several programs, call them in one hook:

   .. code-block:: python

      programs = [first_harmonic, second_harmonic]
      sim.hook["before_period"] = lambda sim: [program(sim) for program in programs]

   :param lattice: the ring, a :py:class:`impactx.elements.KnownElementsList`
   :param names: name or list of names of the :py:class:`impactx.elements.ShortRF` cavities, which share the voltage equally
   :param harmonic: harmonic number
   :param voltage: peak voltage per turn of all cavities in V, constant or as a function of the time in s
   :param phase: phase in degrees, constant or as a function of the time in s. The default is no acceleration.
   :param rigidity: magnetic rigidity of the ring in T m as a function of the time in s, instead of ``phase``: the phase is such that the momentum of the reference particle follows it
   :param above_transition: select the stable phase above transition for ``rigidity`` and for the default of ``phase``
   :param circumference: circumference in m, by default the length of the lattice

.. py:class:: impactx.programs.ElementProgram(lattice, names, *, of="time", relative=False, **attributes)

   Change attributes of elements as functions of the time or of the turn.
   Use it as the hook ``before_period``, or as the hook ``before_element`` for changes within a turn.

   .. code-block:: python

      from impactx.programs import ElementProgram, table

      # increase the strength of two quadrupoles by 1 % within 1 ms
      sim.hook["before_period"] = ElementProgram(
          sim.lattice, ["qf", "qd"], relative=True, k=table([0.0, 1.0e-3], [1.0, 1.01])
      )

   :param lattice: a :py:class:`impactx.elements.KnownElementsList`
   :param names: name or list of names. All elements with these names are changed.
   :param of: ``"time"`` for functions of the time of the reference particle in s, or ``"turn"`` for functions of the turn, which is zero in the first turn
   :param relative: multiply the attributes at the creation of the program with the functions, also all entries of attributes that are lists
   :param attributes: functions or numbers for the attributes of the elements

.. py:function:: impactx.programs.table(times, values)

   Linear interpolation of a table, constant before the first and after the last time.

   :param times: increasing times in s, or turns
   :param values: values at these times
   :return: the value as a function of the time

.. py:function:: impactx.programs.barrier_waveform(early, late, width, num_values=1024)

   Waveform of a barrier cavity, for :py:class:`impactx.elements.RFWaveform`.

   Two half waves of a sine confine the beam between them: particles that arrive early lose energy and particles that arrive late gain energy.
   This is the stable direction below transition. Use a negative voltage above transition.

   :param early: center of the first half wave relative to the reference particle, in units of the revolution period
   :param late: center of the second half wave relative to the reference particle, in units of the revolution period
   :param width: full width of a half wave in units of the revolution period
   :param num_values: number of values in a revolution period
   :return: list of values with a peak of one


.. _usage-python-impedance:

Impedance Models
----------------

The module ``impactx.impedance`` calculates impedances for the elements :py:class:`impactx.elements.LongitudinalImpedance`, :py:class:`impactx.elements.TransverseImpedance`, and :py:class:`impactx.elements.DetuningImpedance`.
Fields are proportional to :math:`\exp(-i \omega t)`: the impedance of an inductance has a negative imaginary part.

.. py:function:: impactx.impedance.table(frequency, impedance)

   Arguments ``frequency``, ``real``, and ``imag`` of the impedance elements.

   :param frequency: frequencies in Hz, not negative and increasing
   :param impedance: complex impedance at these frequencies
   :return: dictionary of keyword arguments

.. py:function:: impactx.impedance.resonator(frequency, shunt_impedance, quality_factor, resonance)

   Longitudinal impedance of a resonator in Ohm,

   .. math::

      Z_\parallel = \frac{R}{1 + i Q (f_r / f - f / f_r)}

   :param frequency: frequencies :math:`f` in Hz
   :param shunt_impedance: shunt impedance :math:`R` in Ohm
   :param quality_factor: quality factor :math:`Q`
   :param resonance: resonance frequency :math:`f_r` in Hz

.. py:function:: impactx.impedance.transverse_resonator(frequency, shunt_impedance, quality_factor, resonance)

   Transverse impedance of a resonator in Ohm/m,

   .. math::

      Z_\perp = \frac{f_r}{f} \frac{R}{1 + i Q (f_r / f - f / f_r)}

   :param frequency: frequencies :math:`f` in Hz
   :param shunt_impedance: shunt impedance :math:`R` in Ohm/m
   :param quality_factor: quality factor :math:`Q`
   :param resonance: resonance frequency :math:`f_r` in Hz

.. py:function:: impactx.impedance.resistive_wall(frequency, length, radius, conductivity)

   Longitudinal impedance of a round pipe with a thick resistive wall in Ohm,

   .. math::

      Z_\parallel = \frac{L (1 - i)}{2 \pi b} \sqrt{\frac{\mu_0 \omega}{2 \sigma}}

   :param frequency: frequencies in Hz
   :param length: length :math:`L` of the pipe in m
   :param radius: inner radius :math:`b` of the pipe in m
   :param conductivity: conductivity :math:`\sigma` of the wall in S/m

.. py:function:: impactx.impedance.transverse_resistive_wall(frequency, length, radius, conductivity, beta=1.0)

   Transverse impedance of a round pipe with a thick resistive wall in Ohm/m, :math:`Z_\perp = 2 \beta c / (b^2 \omega) \, Z_\parallel`.

   :param frequency: frequencies in Hz, larger than zero
   :param length: length of the pipe in m
   :param radius: inner radius of the pipe in m
   :param conductivity: conductivity of the wall in S/m
   :param beta: velocity of the beam in units of the speed of light

.. py:function:: impactx.impedance.parallel_plates(round_impedance)

   Transverse and detuning impedances of two parallel resistive plates above and below the beam.
   They are the impedance of a round pipe times the factors in :ref:`Impedances of Rings <theory-ring-impedances>`, for a relativistic beam.

   :param round_impedance: transverse impedance of a round pipe with the radius of half of the distance of the plates
   :return: dictionary with the impedances ``dipole_x`` and ``dipole_y`` for :py:class:`impactx.elements.TransverseImpedance`, and ``detuning_x`` and ``detuning_y`` for :py:class:`impactx.elements.DetuningImpedance`


Coordinate Transformation
-------------------------

.. py:class:: impactx.CoordSystem

   Enumerated type for the coordinate system of particle data: the independent variable is either the position :math:`s` or the time :math:`t`.

   :param s: fixed :math:`s` (the ImpactX default)
   :param t: fixed :math:`t`

.. py:function:: impactx.push(pc, element, step=0, period=0)

   Push a whole particle beam, including the reference particle, through an element.
   Acts on the element passed in.

   :param pc: the particle container to push
   :param element: the element to push through
   :param step: global step, for diagnostics
   :param period: the current period, for a periodic lattice

.. py:function:: impactx.push(ref, element)
   :no-index:

   Push only the reference particle through an element.

.. py:function:: impactx.reverse(element)

   Reverse an element in place, so that pushing particles through it reverses the effect of
   the original element. Acts on the element passed in, so an element that sits at several
   lattice positions is reversed at all of them.

.. py:function:: impactx.coordinate_transformation(pc, direction)

   Transform the coordinates of the particles in a particle container either to fixed :math:`t` or to fixed :math:`s`.
   Both directions take the reference energy from ``pc.ref.pt`` at the time of the call.
   The longitudinal attributes are renamed accordingly, see :py:attr:`impactx.ParticleContainer.coord_system`.

   Prefer :py:meth:`impactx.ParticleContainer.at_fixed_t`, which pairs both transformations and restores fixed :math:`s` if an exception is raised.

   :param pc: :py:class:`impactx.ParticleContainer` whose particle coordinates are to be transformed.
   :param direction: :py:class:`impactx.CoordSystem` to transform to; must differ from ``pc.coord_system``.
