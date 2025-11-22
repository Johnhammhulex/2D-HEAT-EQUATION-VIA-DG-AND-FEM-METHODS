%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% 2D HEAT EQUATION VIA DG AND FEM METHODS
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
clear;x0 = 0;y0 = 0;lx = 1.0;ly = 1.0;h = 0.05;dt = 0.001; % Time step
T = 1.0; % Total simulation time

[node, n, element, en] = FEMmesh(x0, y0, lx, ly, h);

f = @(x, y) 2 * x.^2 + 2 * y.^2;
u_exact = @(x, y) x.^2 .* y.^2;
u_init = @(x, y) x .* (1 - x) .* y .* (1 - y); % Initial condition

% Gauss points and weights
g_ksi = [0.5, 0.5, 0.0];
g_eta = [0.0, 0.5, 0.5];
w = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0];
gn = length(g_ksi);

% Initial condition
u = zeros(n, 1);
for i = 1:n
    u(i) = u_init(node(i, 1), node(i, 2));
end

% Penalty parameter for numerical flux
penalty = 1e2;

% Time-stepping loop
num_steps = ceil(T / dt);
figure;
for t = 1:num_steps
    A = zeros(n, n);
    b = zeros(n, 1);

    for ei = 1:en
        for gi = 1:gn
            [phi, dxphi, dyphi, vol] = shapefunction(node, element, ei, g_ksi(gi), g_eta(gi));

            for i = 1:3
                ii = element(ei, i);

                x = 0;
                y = 0;
                for j = 1:3
                    jj = element(ei, j);

                    % Volume integrals
                    A(ii, jj) = A(ii, jj) + w(gi) * (dxphi(i) * dxphi(j) + dyphi(i) * dyphi(j)) * vol;

                    x = x + phi(j) * node(jj, 1);
                    y = y + phi(j) * node(jj, 2);
                end

                b(ii) = b(ii) - w(gi) * (phi(i) * f(x, y)) * vol;
            end
        end
    end

    % Add DG flux terms
    for ei = 1:en
        nodes = element(ei, :);
        for edge = 1:3
            n1 = nodes(edge);
            n2 = nodes(mod(edge, 3) + 1);

            if n1 > n2
                n1 = nodes(mod(edge, 3) + 1);
                n2 = nodes(edge);
            end

            % Compute normal vector and edge length
            nx = node(n2, 2) - node(n1, 2);
            ny = node(n1, 1) - node(n2, 1);
            length = sqrt(nx^2 + ny^2);
            nx = nx / length;
            ny = ny / length;

            for gi = 1:gn
                [phi1, dxphi1, dyphi1, vol1] = shapefunction(node, element, ei, g_ksi(gi), g_eta(gi));
                for i = 1:3
                    ii = element(ei, i);
                    for j = 1:3
                        jj = element(ei, j);

                        % Numerical flux terms
                        flux = penalty * length * phi1(i) * phi1(j);
                        A(ii, jj) = A(ii, jj) + flux;
                    end
                end
            end
        end
    end

    % Impose the boundary condition
    for i = 1:n
        if node(i, 1) == 0 || node(i, 1) == 1 || node(i, 2) == 0 || node(i, 2) == 1
            A(i, :) = zeros(1, n);
            A(i, i) = 1.0;
            b(i) = u_exact(node(i, 1), node(i, 2));
        end
    end

    % Solve the linear system
    As = sparse(A);
    u_new = As \ (u + dt * b);

    % Update the solution
    u = u_new;

    % Plot the solution
    trisurf(element, node(:, 1), node(:, 2), u);
    xlabel('x');
    ylabel('y');
    zlabel('u');
    title(sprintf('Heat Equation at t = %.3f', t * dt));
    colorbar;
    caxis([0, 0.1]);
    drawnow;
end
