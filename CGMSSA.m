function [CGMSSA_final, CGMSSA_position, CGMSSA_iter] = CGMSSA(pop, M,c,d,dim,fobj,func_num)
    P_percent = 0.2;
    pNum = round( pop *  P_percent );
    lb= c.*ones( 1,dim );
    ub= d.*ones( 1,dim );
    %% ===================== 【敏感性待调参数：G0、R0、eta在这里改！对齐论文符号】=====================
    G0 = 150;
    R0 = 120;   % 新增：斥力初始权重R0，论文R(t)初值
    eta = 20;   % 把原来alpha改成eta，和论文符号统一
    % 其他固定超参
    omega     = 0.4;
    lambda_max= 0.6;
    sigma_cauchy = 0.3;
    eta_max = 0.8;
    eta_min = 0.4;
    v_max = (ub(1)-lb(1))*0.15;
    eps = 1e-50;%全局极小常数，统一
    % ==============================================================================
    x = zeros(pop,dim);
    fit = zeros(pop,1);
    for i = 1 : pop
        x( i, : ) = lb + (ub - lb) .* rand( 1, dim );
        fit( i ) = fobj( x( i, : )',func_num ) ;
    end
    pFit = fit;
    pX = x;
    [ CGMSSA_final, bestI ] = min( fit );
    CGMSSA_position = x( bestI, : );
    cellRows = ceil(sqrt(pop));
    cellCols = ceil(pop / cellRows);
    V_follower = zeros(pop,dim);
    CGMSSA_iter = zeros(M,1);

    for t = 1 : M
        [ ~, sortIndex ] = sort( pFit );
        [fmax,B]=max( pFit );
        worse= pX(B,:);
        r2=rand(1);
        popMean = mean(pX,1);
        distSum = 0;
        for ii=1:pop
            distSum = distSum + norm(pX(ii,:)-popMean);
        end
        Div_t = distSum / pop;
        maxDiv = norm(ub-lb);
        Div_t = Div_t / maxDiv;
        lambda_t = lambda_max * (1 - t/M) * (1 - Div_t);
        getMooreNeighbor = @(idx) getNeighborIdx(idx,cellRows,cellCols,pop);
        
        % =========【对齐论文式(6)：本代适应度min-max归一化，用于博弈收益】=========
        f_tmin = min(pFit);
        f_tmax = max(pFit);

        if(r2<0.8)
            for ii = 1 : pNum
                idx = sortIndex(ii);
                X_ij = pX(idx,:);
                f_old_val = fobj(X_ij',func_num);
                neighborIdxList = getMooreNeighbor(idx);
                fitNeb = pFit(neighborIdxList);
                [~,posBestNeb] = min(fitNeb);
                Lbest = pX(neighborIdxList(posBestNeb),:);
                beta = rand() * omega;
                r1=rand(1);
                X_candidate = X_ij * exp( -(ii)/(r1*M) ) + beta .* (Lbest - X_ij);
                f_cand_val = fobj(X_candidate',func_num);

                count_ngh = length(neighborIdxList);
                rho = count_ngh / 8;
                % 归一化适应度 式(6)
                f_bar_cand = (f_cand_val - f_tmin)/(f_tmax - f_tmin + eps);
                f_bar_old  = (f_old_val - f_tmin)/(f_tmax - f_tmin + eps);
                % 博弈收益 式(7)
                U_candidate = -f_bar_cand - lambda_t * rho;
                U_old       = -f_bar_old  - lambda_t * rho;
                if(U_candidate > U_old)
                    S_next = X_candidate;
                else
                    cauchy_rnd = cauchy_rand(1,dim,sigma_cauchy);
                    S_next = X_ij + cauchy_rnd .* X_ij;
                end
                S_next = Bounds(S_next,lb,ub);
                x(idx,:) = S_next;
                fit(idx) = fobj( x(idx,:)',func_num );
            end
        else
            for ii = 1 : pNum
                idx = sortIndex(ii);
                X_ij = pX(idx,:);
                f_old_val = fobj(X_ij',func_num);
                neighborIdxList = getMooreNeighbor(idx);
                fitNeb = pFit(neighborIdxList);
                [~,posBestNeb] = min(fitNeb);
                Lbest = pX(neighborIdxList(posBestNeb),:);
                beta = rand() * omega;
                X_candidate = X_ij + randn(1)*ones(1,dim) + beta .* (Lbest - X_ij);
                f_cand_val = fobj(X_candidate',func_num);

                count_ngh = length(neighborIdxList);
                rho = count_ngh / 8;
                f_bar_cand = (f_cand_val - f_tmin)/(f_tmax - f_tmin + eps);
                f_bar_old  = (f_old_val - f_tmin)/(f_tmax - f_tmin + eps);
                U_candidate = -f_bar_cand - lambda_t * rho;
                U_old       = -f_bar_old  - lambda_t * rho;
                if(U_candidate > U_old)
                    S_next = X_candidate;
                else
                    cauchy_rnd = cauchy_rand(1,dim,sigma_cauchy);
                    S_next = X_ij + cauchy_rnd .* X_ij;
                end
                S_next = Bounds(S_next,lb,ub);
                x(idx,:) = S_next;
                fit(idx) = fobj( x(idx,:)',func_num );
            end
        end
        % =========【对齐论文：G(t)、R(t)两个独立衰减系数】=========
        G = G0 * exp( -eta * t / M );
        R = R0 * exp( -eta * t / M );
        producer_index_set = sortIndex(1:pNum);
        [~,best_prod_subidx] = min(pFit(producer_index_set));
        X_grav_source = pX(producer_index_set(best_prod_subidx),:) + 0.01*randn(1,dim);
        followerIndex = sortIndex(pNum+1:end);
        eta_mom = eta_max - (eta_max - eta_min)*t/M;
        N_fol = length(followerIndex);
        all_fol_X = pX(followerIndex,:);
        pair_dist = [];
        for m = 1:N_fol
            for n = m+1:N_fol
                d_tmp = norm(all_fol_X(m,:)-all_fol_X(n,:));
                pair_dist = [pair_dist, d_tmp];
            end
        end
        rho_global = mean(pair_dist);
        for s = 1:N_fol
            idx_s = followerIndex(s);
            Xi = pX(idx_s,:);
            dist_all = vecnorm(all_fol_X - Xi,2,2);
            rho_i = sum(dist_all)/N_fol;
            r_rho = rho_i/(rho_global + eps);
            F_grav = G .* (X_grav_source - Xi);
            rho_i_safe = max(rho_i,1e-4);
            if r_rho < 1
                F_rep = R * (1/rho_i_safe) .* (Xi - mean(all_fol_X,1));
            else
                F_rep = zeros(1,dim);
            end
            V_follower(idx_s,:) = eta_mom * V_follower(idx_s,:) + F_grav - F_rep;
            V_follower(idx_s,:) = max( min(V_follower(idx_s,:), v_max), -v_max );
            x(idx_s,:) = Xi + V_follower(idx_s,:);
            x(idx_s,:) = Bounds(x(idx_s,:),lb,ub);
            fit(idx_s) = fobj( x(idx_s,:)',func_num );
        end
        % 警戒者
        guard_num = round(0.1*pop);
        guard_idx = sortIndex(randperm(pop,guard_num));
        for j = 1:length(guard_idx)
            jj = guard_idx(j);
            if( pFit(jj) > CGMSSA_final )
                x(jj, :)=CGMSSA_position+(randn(1,dim)).*(abs(pX(jj, :)-CGMSSA_position));
            else
                x(jj, :)=pX(jj, :)+(2*rand(1)-1)*(abs(pX(jj, :)-worse))/( pFit(jj)-fmax+eps);
            end
            x(jj, :)=Bounds(x(jj, :), lb, ub);
            fit(jj)=fobj(x(jj,:)',func_num);
        end
        % 更新个体最优、全局最优
        for i = 1 : pop
            if ( fit( i ) < pFit( i ) )
                pFit( i ) = fit( i );
                pX( i, : ) = x( i, : );
            end
            if( pFit( i ) < CGMSSA_final )
                CGMSSA_final = pFit( i );
                CGMSSA_position = pX( i, : );
            end
        end
        CGMSSA_iter(t)=CGMSSA_final;
    end
end

%% 子函数：边界裁剪
function s = Bounds( s, Lb, Ub)
    temp = s;
    I = temp < Lb;
    temp(I) = Lb(I);
    J = temp > Ub;
    temp(J) = Ub(J);
    s = temp;
end
%% 子函数：Moore邻域周期边界
function neighborList = getNeighborIdx(idx,rows,cols,popTotal)
    row = ceil(idx / cols);
    col = idx - (row-1)*cols;
    dRow = [-1,-1,-1, 0,0, 1,1,1];
    dCol = [-1, 0, 1,-1,1,-1,0,1];
    neighborList = [];
    for k=1:8
        nr = row + dRow(k);
        nc = col + dCol(k);
        if(nr<1) nr=rows; end
        if(nr>rows) nr=1; end
        if(nc<1) nc=cols; end
        if(nc>cols) nc=1; end
        nidx = (nr-1)*cols + nc;
        if(nidx <= popTotal && nidx>=1)
            neighborList = [neighborList, nidx];
        end
    end
end
%% 子函数：柯西随机数
function r = cauchy_rand(nRow,nCol,sigma)
    r = sigma * tan( rand(nRow,nCol)*pi - pi/2 );
    r( abs(r)>1e4 ) = sign(r(abs(r)>1e4))*1e4;
end

