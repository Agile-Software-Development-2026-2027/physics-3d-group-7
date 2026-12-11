---
trigger: always_on
---

## Architecture & UI

* The application follows strictly the `MVC` and `Pipes And Filter` pattern, to follow them properly remember to avoid putting everything into a single controller, and avoid switching to other execution pipelines; specialized processing on external hardware may allows breaking `Pipes And Filter` like running the whole pipeline on the GPU or multiple GPU (though kernels would still allow `Pipes And Filter` to be enforced in this case)
* The application layout is mainly divided in 4 sections
  * The toolbar at the top to control various aspect of the application
  * The left pane to change how informations are shown to the user
  * Central pane to visualize a volume/analysis
  * Right panel to control what the analysis will/has done
    Keep these 4 section clearly separated, and warn the user if they are trying to break encapsulation.
* Never hardcode styles directly into the components, in `src/apkit4d/gui/theme/` you will find everything already available, if nothing fits the requirements add elements but always try and reuse what it is available.
* Remember that everything that gets added to the GUI should have an implementation available in the CLI.

## Algorithms & Code Quality

* When asked to add a new algorithm always check the parity against reference before adding it, T1 can be added as a direct replacement in the backend, T3 needs to be labeled a different algorithm, T2 needs confirmation from the user, check the benchmarking suite to do the proper test for each case
* When adding a new algorithm do not copy it 1-1 chances are some part of that algorithm are already present in the codebase, reuse what is available to leverage existing tests.
* Avoid adding magic values inside the function, each value should have a name to understand easily what it is.
* Check the license when adding new libraries that may create problems when releasing the application publicly, this is an open-source program, check the latest license in the project root.

## Documentation

* Each time you edit a user facing components (UI/GUI/Functionality) update the documentation to keep it updated and relevant for new users
* New algorithm MAY require a new documentation page explaining them

## Git, Releases & Governance

* **CRITICAL**: Never push directly to `main`the `main` branch is locked on remote and requires a Pull Request. Ensure all tests pass locally first, then ask the user to create a Pull Request so that the tests can also run on a different machine to verify everything was committed properly. Guide the user through all the appropriate steps (with suggested commands) to properly merge new parts of the application.
* To update the application version the push needs to be connected to a TAG, remember this to the user when it seems they're trying to push a new version of the application.
* **CRITICAL**: You're not allowed to edit the `code-of-conduct.md` suggest changes to the user if it seems he need some but never do them yourself, the conduct is tracked in git so the user should be responsible to changing how the project is managed.